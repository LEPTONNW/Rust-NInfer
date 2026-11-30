use libloading::os::windows::Library;
use std::ffi::{CStr, c_char, c_void};

type Device = *mut c_void;
type Query = unsafe extern "C" fn(Device, *mut MemoryInfo) -> i32;
type Shutdown = unsafe extern "C" fn() -> i32;

#[repr(C)]
#[derive(Default)]
struct MemoryInfo {
    version: u32,
    total: u64,
    reserved: u64,
    free: u64,
    used: u64,
}

pub struct Meter {
    _library: Library,
    device: Device,
    query: Query,
    shutdown: Shutdown,
}

impl Meter {
    pub fn open(bus_id: &CStr) -> Option<Self> {
        // NVML is optional. Load the driver-installed copy from System32 only.
        unsafe {
            let lib = Library::load_with_flags("nvml.dll", 0x800).ok()?;
            let init = *lib
                .get::<unsafe extern "C" fn() -> i32>(b"nvmlInit_v2\0")
                .ok()?;
            let handle = *lib
                .get::<unsafe extern "C" fn(*const c_char, *mut Device) -> i32>(
                    b"nvmlDeviceGetHandleByPciBusId_v2\0",
                )
                .ok()?;
            let query = *lib.get::<Query>(b"nvmlDeviceGetMemoryInfo_v2\0").ok()?;
            let shutdown = *lib.get::<Shutdown>(b"nvmlShutdown\0").ok()?;
            if init() != 0 {
                return None;
            }
            let mut device = std::ptr::null_mut();
            if handle(bus_id.as_ptr(), &mut device) != 0 {
                shutdown();
                return None;
            }
            Some(Self {
                _library: lib,
                device,
                query,
                shutdown,
            })
        }
    }

    pub fn headroom(&self) -> Option<usize> {
        let mut info = MemoryInfo {
            version: (2 << 24) | size_of::<MemoryInfo>() as u32,
            ..Default::default()
        };
        if unsafe { (self.query)(self.device, &mut info) } != 0 {
            return None;
        }
        // 23.1 GiB (rounded down to MiB), allowing for display activity
        // between the device-wide measurement and the optional allocation.
        Some(((23654usize - 48) << 20).saturating_sub(info.used as usize))
    }
}

impl Drop for Meter {
    fn drop(&mut self) {
        unsafe {
            (self.shutdown)();
        }
    }
}
