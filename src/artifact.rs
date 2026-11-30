use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::OpenOptions, os::windows::fs::OpenOptionsExt, path::Path};

// The GPU programs specialize these layouts and model dimensions. Authenticate the complete
// directory before trusting any shape, group size, offset or sliced binding in a kernel launch.
const DIRECTORY_HASH: &str = "f516f1dc443f0a5b257f4026a9a8adbcd52bb02f5504e1503c2407e401ee1fed";
pub const MODEL_BYTES: usize = 18_178_405_888;
#[derive(Deserialize)]
pub struct Object {
    pub id: String,
    pub offset: usize,
    pub bytes: usize,
    pub kind: String,
    #[serde(default)]
    pub format: String,
    #[serde(default)]
    pub shape: Vec<usize>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Binding {
    Whole { object: String },
    Slices { parts: Vec<Part> },
}
#[derive(Deserialize)]
struct Part {
    object: String,
    range: [usize; 2],
}
#[derive(Deserialize)]
struct Directory {
    pub objects: Vec<Object>,
    bindings: HashMap<String, Binding>,
    pub components: HashMap<String, Value>,
    pub metadata: Value,
}
#[derive(Clone, Copy)]
pub struct View {
    pub object: usize,
    pub first: usize,
    pub elements: usize,
}
pub struct Artifact {
    map: Mmap,
    _file: std::fs::File,
    start: usize,
    pub objects: Vec<Object>,
    ids: HashMap<String, usize>,
    pub bindings: HashMap<String, View>,
    pub components: HashMap<String, Value>,
    pub name: String,
}
impl Artifact {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_checked(
            path,
            MODEL_BYTES,
            DIRECTORY_HASH,
            &[
                0xc8, 0x5a, 0x11, 0x8f, 0xd3, 0x5b, 0x46, 0xf5, 0xb0, 0x87, 0x41, 0x0d, 0x2e, 0x07,
                0xff, 0xf9,
            ],
        )
    }
    pub fn open_dflash2(path: &Path) -> Result<Self> {
        Self::open_checked(
            path,
            19_782_447_364,
            "97e912154461ef749b3b6761c2286302dedfc2db0dce86ca426a1aac9d215de7",
            &[
                0x0c, 0x45, 0x6d, 0xf7, 0x8c, 0xad, 0x4d, 0x6d, 0x88, 0xd2, 0x22, 0xa9, 0xa9, 0x7f,
                0x53, 0xce,
            ],
        )
    }
    fn open_checked(path: &Path, bytes: usize, hash: &str, id: &[u8; 16]) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(path)
            .with_context(|| path.display().to_string())?;
        ensure!(
            file.metadata()?.len() == bytes as u64,
            "unexpected artifact size (expected {bytes} bytes)"
        );
        // FILE_SHARE_READ denies concurrent writers/truncation for the lifetime of the mapping.
        let map = unsafe { MmapOptions::new().map(&file)? };
        ensure!(&map[..8] == b"NINFER\0\x03", "invalid NInfer v3 header");
        let size = usize::try_from(u64::from_le_bytes(map[8..16].try_into()?))?;
        let end = 32usize.checked_add(size).context("directory overflow")?;
        let raw = map.get(32..end).context("truncated directory")?;
        ensure!(
            format!("{:x}", Sha256::digest(raw)) == hash,
            "model directory differs from the supported artifact"
        );
        ensure!(&map[16..32] == id, "artifact ID differs");
        let d: Directory = serde_json::from_slice(raw)?;
        let start = end.next_multiple_of(4096);
        let mut ids = HashMap::new();
        for (index, o) in d.objects.iter().enumerate() {
            ensure!(
                ids.insert(o.id.clone(), index).is_none(),
                "duplicate object {}",
                o.id
            );
            ensure!(
                o.offset <= map.len() - start && o.bytes <= map.len() - start - o.offset,
                "invalid object {}",
                o.id
            );
        }
        let mut bindings = HashMap::new();
        for (key, b) in d.bindings {
            let (id, range) = match b {
                Binding::Whole { object } => (object, None),
                Binding::Slices { mut parts } if parts.len() == 1 => {
                    let p = parts.pop().unwrap();
                    (p.object, Some(p.range))
                }
                _ => bail!("unsupported split binding {key}"),
            };
            let object = *ids.get(&id).context("missing object")?;
            let total = d.objects[object]
                .shape
                .iter()
                .try_fold(1usize, |n, v| n.checked_mul(*v))
                .context("shape overflow")?;
            let [first, last] = range.unwrap_or([0, total]);
            ensure!(first < last && last <= total, "invalid tensor view {key}");
            bindings.insert(
                key,
                View {
                    object,
                    first,
                    elements: last - first,
                },
            );
        }
        Ok(Self {
            map,
            _file: file,
            start,
            objects: d.objects,
            ids,
            bindings,
            components: d.components,
            name: d.metadata["name"]
                .as_str()
                .context("missing model name")?
                .into(),
        })
    }
    pub fn bytes(&self, i: usize) -> &[u8] {
        let o = &self.objects[i];
        &self.map[self.start + o.offset..self.start + o.offset + o.bytes]
    }
    pub fn resource(&self, component: &str, name: &str) -> Result<&[u8]> {
        let id = self.components[component]["resources"][name]
            .as_str()
            .context("missing resource")?;
        Ok(self.bytes(*self.ids.get(id).context("invalid resource binding")?))
    }
    pub fn get(&self, name: &str) -> Result<View> {
        self.bindings
            .get(name)
            .copied()
            .with_context(|| format!("missing {name}"))
    }
}
