use anyhow::{Context, Result, ensure};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ffi::{CStr, CString, c_void},
    ptr,
    sync::Arc,
};

type Handle = *mut c_void;
#[repr(C)]
struct KernelNode {
    func: Handle,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    params: *mut *mut c_void,
    extra: *mut *mut c_void,
}
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub enum GraphPart {
    Target(bool, bool, usize, usize),
    Propose(bool, usize, usize),
    Flash(bool, usize, bool),
    FlashAppend,
}
type GraphKey = (GraphPart, usize, u64, u64);
struct Graph(Handle);
struct Recording {
    graph: Graph,
    last: Handle,
    out_of_memory: bool,
}
const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            cuGraphDestroy(self.0);
        }
    }
}
struct Executable(Handle);
impl Drop for Executable {
    fn drop(&mut self) {
        unsafe {
            cuGraphExecDestroy(self.0);
        }
    }
}
#[link(name = "nvcuda", kind = "raw-dylib")]
unsafe extern "system" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGet(device: *mut i32, index: i32) -> i32;
    fn cuDeviceGetPCIBusId(id: *mut i8, len: i32, device: i32) -> i32;
    fn cuDeviceGetAttribute(value: *mut i32, attribute: i32, device: i32) -> i32;
    fn cuDevicePrimaryCtxRetain(ctx: *mut Handle, device: i32) -> i32;
    fn cuDevicePrimaryCtxRelease_v2(device: i32) -> i32;
    fn cuCtxSetCurrent(ctx: Handle) -> i32;
    fn cuCtxSynchronize() -> i32;
    fn cuStreamCreate(stream: *mut Handle, flags: u32) -> i32;
    fn cuStreamDestroy_v2(stream: Handle) -> i32;
    fn cuStreamSynchronize(stream: Handle) -> i32;
    fn cuModuleLoadData(module: *mut Handle, image: *const c_void) -> i32;
    fn cuModuleUnload(module: Handle) -> i32;
    fn cuModuleGetFunction(func: *mut Handle, module: Handle, name: *const i8) -> i32;
    fn cuLaunchKernel(
        func: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        args: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;
    fn cuMemAlloc_v2(p: *mut u64, n: usize) -> i32;
    fn cuMemFree_v2(p: u64) -> i32;
    fn cuMemHostAlloc(p: *mut Handle, n: usize, flags: u32) -> i32;
    fn cuMemHostGetDevicePointer_v2(d: *mut u64, h: Handle, flags: u32) -> i32;
    fn cuMemFreeHost(p: Handle) -> i32;
    fn cuMemsetD8_v2(p: u64, val: u8, n: usize) -> i32;
    fn cuMemcpyHtoD_v2(d: u64, h: *const c_void, n: usize) -> i32;
    fn cuMemcpyDtoH_v2(h: *mut c_void, d: u64, n: usize) -> i32;
    fn cuMemcpy(dst: u64, src: u64, n: usize) -> i32;
    fn cuMemcpyAsync(dst: u64, src: u64, n: usize, stream: Handle) -> i32;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;
    fn cuGetErrorString(code: i32, msg: *mut *const i8) -> i32;
    fn cuGraphCreate(graph: *mut Handle, flags: u32) -> i32;
    fn cuGraphAddKernelNode(
        node: *mut Handle,
        graph: Handle,
        deps: *const Handle,
        num: usize,
        params: *const KernelNode,
    ) -> i32;
    fn cuGraphInstantiateWithFlags(exec: *mut Handle, graph: Handle, flags: u64) -> i32;
    fn cuGraphLaunch(exec: Handle, stream: Handle) -> i32;
    fn cuGraphDestroy(graph: Handle) -> i32;
    fn cuGraphExecDestroy(exec: Handle) -> i32;
}
fn check(code: i32, action: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let mut message = ptr::null();
    unsafe {
        cuGetErrorString(code, &mut message);
    }
    let reason = if message.is_null() {
        "unknown error".into()
    } else {
        unsafe { CStr::from_ptr(message) }.to_string_lossy()
    };
    anyhow::bail!("CUDA {action}: {reason} ({code})")
}
struct ContextOwner {
    device: i32,
}
impl Drop for ContextOwner {
    fn drop(&mut self) {
        unsafe {
            cuDevicePrimaryCtxRelease_v2(self.device);
        }
    }
}
pub struct Gpu {
    owner: Arc<ContextOwner>,
    module: Handle,
    functions: RefCell<HashMap<&'static str, Handle>>,
    recording: RefCell<Option<Recording>>,
    graphs: RefCell<HashMap<GraphKey, Executable>>,
    graph_budget_exhausted: Cell<bool>,
    vram: Option<crate::vram::Meter>,
    pub graphs_enabled: bool,
    pub prefill_tiles: usize,
    pub nvfp4_prefill: bool,
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            cuCtxSynchronize();
            self.graphs.get_mut().clear();
            cuModuleUnload(self.module);
        }
    }
}
pub struct Buffer {
    pub p: u64,
    pub bytes: usize,
    host: Handle,
    _owner: Arc<ContextOwner>,
}
// Worker threads bind the same retained primary context before using immutable model weights.
// Mutable request buffers have one request owner; saved prefixes may transfer
// ownership between workers bound to this same primary context.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}
impl Buffer {
    pub fn is_host(&self) -> bool {
        !self.host.is_null()
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if self.host.is_null() {
                cuMemFree_v2(self.p);
            } else {
                cuCtxSynchronize();
                cuMemFreeHost(self.host);
            }
        }
    }
}
impl Gpu {
    pub fn new(device_index: i32) -> Result<Self> {
        unsafe {
            check(cuInit(0), "init")?;
            let mut dev = 0;
            check(cuDeviceGet(&mut dev, device_index), "device")?;
            let (mut major, mut minor) = (0, 0);
            check(
                cuDeviceGetAttribute(&mut major, 75, dev),
                "compute capability",
            )?;
            check(
                cuDeviceGetAttribute(&mut minor, 76, dev),
                "compute capability",
            )?;
            ensure!(
                (major, minor) == (12, 0),
                "sm_120 GPU required, got sm_{major}{minor}"
            );
            let mut ctx = ptr::null_mut();
            check(cuDevicePrimaryCtxRetain(&mut ctx, dev), "primary context")?;
            let owner = Arc::new(ContextOwner { device: dev });
            check(cuCtxSetCurrent(ctx), "set context")?;
            let mut module = ptr::null_mut();
            let code = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.cubin"));
            check(
                cuModuleLoadData(&mut module, code.as_ptr().cast()),
                "load Rust kernels",
            )?;
            Ok(Self {
                owner,
                module,
                functions: Default::default(),
                recording: Default::default(),
                graphs: Default::default(),
                graph_budget_exhausted: Cell::new(false),
                vram: None,
                graphs_enabled: true,
                prefill_tiles: 1,
                nvfp4_prefill: false,
            })
        }
    }
    pub fn enable_vram_budget(&mut self) {
        let mut id = [0i8; 32];
        if unsafe { cuDeviceGetPCIBusId(id.as_mut_ptr(), id.len() as i32, self.owner.device) } == 0
        {
            self.vram = crate::vram::Meter::open(unsafe { CStr::from_ptr(id.as_ptr()) });
        }
    }
    pub fn vram_headroom(&self) -> Option<usize> {
        self.vram.as_ref()?.headroom()
    }
    pub fn free(&self) -> Result<usize> {
        let (mut free, mut total) = (0, 0);
        check(
            unsafe { cuMemGetInfo_v2(&mut free, &mut total) },
            "available memory",
        )?;
        Ok(free)
    }
    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        self.try_alloc(bytes)?
            .with_context(|| format!("CUDA device out of memory allocating {bytes} bytes"))
    }
    pub fn try_alloc(&self, bytes: usize) -> Result<Option<Buffer>> {
        let mut p = 0;
        ensure!(bytes > 0, "zero allocation");
        let status = unsafe { cuMemAlloc_v2(&mut p, bytes) };
        if status == CUDA_ERROR_OUT_OF_MEMORY {
            return Ok(None);
        }
        check(status, "allocate device memory").with_context(|| format!("{bytes} bytes"))?;
        Ok(Some(Buffer {
            p,
            bytes,
            host: ptr::null_mut(),
            _owner: self.owner.clone(),
        }))
    }
    pub fn mapped(&self, bytes: usize) -> Result<Buffer> {
        unsafe {
            let mut h = ptr::null_mut();
            check(cuMemHostAlloc(&mut h, bytes, 2), "allocate mapped host KV")?;
            let mut p = 0;
            let status = cuMemHostGetDevicePointer_v2(&mut p, h, 0);
            if status != 0 {
                cuMemFreeHost(h);
                check(status, "map host KV")?
            }
            Ok(Buffer {
                p,
                bytes,
                host: h,
                _owner: self.owner.clone(),
            })
        }
    }
    pub fn filled(&self, data: &[u8]) -> Result<Buffer> {
        let b = self.alloc(data.len())?;
        upload(b.p, data)?;
        Ok(b)
    }
    pub fn zero(&self, bytes: usize) -> Result<Buffer> {
        let b = self.alloc(bytes)?;
        clear(&b)?;
        Ok(b)
    }
    pub fn launch(
        &self,
        name: &'static str,
        gx: usize,
        gy: usize,
        threads: u32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let mut funcs = self.functions.borrow_mut();
        let func = match funcs.get(name) {
            Some(f) => *f,
            None => {
                let mut f = ptr::null_mut();
                let c = CString::new(name)?;
                check(
                    unsafe { cuModuleGetFunction(&mut f, self.module, c.as_ptr()) },
                    name,
                )?;
                funcs.insert(name, f);
                f
            }
        };
        if let Some(record) = self.recording.borrow_mut().as_mut() {
            if record.out_of_memory {
                return Ok(());
            }
            let param = KernelNode {
                func,
                grid: [gx.try_into()?, gy.try_into()?, 1],
                block: [threads, 1, 1],
                shared: 0,
                params: params.as_mut_ptr(),
                extra: ptr::null_mut(),
            };
            let mut node = ptr::null_mut();
            let dep = if record.last.is_null() {
                ptr::null()
            } else {
                std::ptr::from_ref(&record.last)
            };
            let status = unsafe {
                cuGraphAddKernelNode(
                    &mut node,
                    record.graph.0,
                    dep,
                    usize::from(!record.last.is_null()),
                    &param,
                )
            };
            if status == CUDA_ERROR_OUT_OF_MEMORY {
                // Finish arena bookkeeping; none of the recorded nodes have run yet.
                record.out_of_memory = true;
                return Ok(());
            }
            check(status, name)?;
            record.last = node;
            Ok(())
        } else {
            check(
                unsafe {
                    cuLaunchKernel(
                        func,
                        gx.try_into()?,
                        gy.try_into()?,
                        1,
                        threads,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                name,
            )
        }
    }
    pub fn reset_graphs(&self) {
        self.graphs.borrow_mut().clear();
        self.graph_budget_exhausted.set(false);
    }
    pub fn replay(&self, key: GraphKey, mut construct: impl FnMut() -> Result<()>) -> Result<()> {
        if let Some(exec) = self.graphs.borrow().get(&key) {
            return check(
                unsafe { cuGraphLaunch(exec.0, ptr::null_mut()) },
                "replay decode graph",
            );
        }
        if self.graph_budget_exhausted.get() || self.graphs.borrow().len() >= 384 {
            return construct();
        }
        let mut graph = ptr::null_mut();
        let status = unsafe { cuGraphCreate(&mut graph, 0) };
        if status == CUDA_ERROR_OUT_OF_MEMORY {
            self.graph_budget_exhausted.set(true);
            return construct();
        }
        check(status, "create graph")?;
        self.recording.replace(Some(Recording {
            graph: Graph(graph),
            last: ptr::null_mut(),
            out_of_memory: false,
        }));
        let result = construct();
        let record = self.recording.take().unwrap();
        result?;
        if record.out_of_memory {
            drop(record);
            self.graph_budget_exhausted.set(true);
            return construct();
        }
        let graph = record.graph;
        let mut exec = ptr::null_mut();
        let status = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph.0, 0) };
        if status == CUDA_ERROR_OUT_OF_MEMORY {
            drop(graph);
            self.graph_budget_exhausted.set(true);
            return construct();
        }
        check(status, "instantiate graph")?;
        self.graphs.borrow_mut().insert(key, Executable(exec));
        check(
            unsafe { cuGraphLaunch(exec, ptr::null_mut()) },
            "launch decode graph",
        )
    }
}
pub fn wait_for_default_stream() -> Result<()> {
    check(
        unsafe { cuStreamSynchronize(ptr::null_mut()) },
        "wait for prefill",
    )
}
pub fn clear(b: &Buffer) -> Result<()> {
    check(unsafe { cuMemsetD8_v2(b.p, 0, b.bytes) }, "clear state")
}
pub fn upload(p: u64, data: &[u8]) -> Result<()> {
    check(
        unsafe { cuMemcpyHtoD_v2(p, data.as_ptr().cast(), data.len()) },
        "upload",
    )
}
pub fn download(p: u64, data: &mut [u8]) -> Result<()> {
    check(
        unsafe { cuMemcpyDtoH_v2(data.as_mut_ptr().cast(), p, data.len()) },
        "download",
    )
}
pub fn copy(dst: u64, src: u64, bytes: usize) -> Result<()> {
    check(unsafe { cuMemcpy(dst, src, bytes) }, "unified-address copy")
}

// Callers own all buffers until this returns. Synchronize queued work even if
// a later copy failed to submit, before any of those buffers can be released.
pub fn copy_batch(copies: &[(u64, u64, usize)]) -> Result<()> {
    if copies.is_empty() {
        return Ok(());
    }
    wait_for_default_stream()?;
    let mut stream = ptr::null_mut();
    check(
        unsafe { cuStreamCreate(&mut stream, 1) },
        "create cache transfer stream",
    )?;
    let submitted = copies.iter().try_for_each(|&(dst, src, bytes)| {
        check(
            unsafe { cuMemcpyAsync(dst, src, bytes, stream) },
            "enqueue cache copy",
        )
    });
    let finished = check(
        unsafe { cuStreamSynchronize(stream) },
        "finish cache copies",
    );
    unsafe { cuStreamDestroy_v2(stream) };
    submitted.and(finished)
}
/// Driver copies scalar launch parameters before returning. Each expression is bound in the
/// enclosing call's temporary scope and must use the width declared by its device entry.
macro_rules! run { ($gpu:expr,$name:expr,$gx:expr,$gy:expr,$threads:expr; $($v:expr),* ) => {{
    $gpu.launch($name,$gx,$gy,$threads,&mut [$(std::ptr::from_ref(&$v).cast_mut().cast()),*])
}}}
pub(crate) use run;

pub struct Arena {
    buffer: Buffer,
    used: usize,
}
impl Arena {
    pub fn new(gpu: &Gpu, bytes: usize) -> Result<Self> {
        Ok(Self {
            buffer: gpu.alloc(bytes)?,
            used: 0,
        })
    }
    pub fn try_new(g: &Gpu, bytes: usize) -> Result<Option<Self>> {
        Ok(g.try_alloc(bytes)?.map(|buffer| Self { buffer, used: 0 }))
    }
    pub fn mark(&self) -> usize {
        self.used
    }
    pub fn cursor(&self) -> u64 {
        self.buffer.p + self.used as u64
    }
    pub fn capacity(&self) -> usize {
        self.buffer.bytes
    }
    pub fn rewind(&mut self, mark: usize) {
        debug_assert!(mark <= self.used);
        self.used = mark;
    }
    pub fn take(&mut self, bytes: usize) -> Result<u64> {
        let start = self.used.next_multiple_of(256);
        self.used = start.checked_add(bytes).context("workspace overflow")?;
        ensure!(
            self.used <= self.buffer.bytes,
            "workspace exhausted ({} / {})",
            self.used,
            self.buffer.bytes
        );
        Ok(self.buffer.p + start as u64)
    }
}
