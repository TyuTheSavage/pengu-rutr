use super::context::VkContext;
use super::ffi::*;

#[derive(Default, Clone, Copy, Debug)]
#[repr(C)]
pub struct Queue {
    pub family: u32,
    pub index: u32,
    pub sent: u64,
    pub begun: u64,
    pub ended: u64,
    pub refused: i32,
    pub lost: u32,
}

const NAME_BYTES: usize = 64;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Unended {
    pub cmd: VkCommandBuffer,
    pub family: u32,
    pub index: u32,
    place: u32,
    pub submission: u32,
    kernel: u32,
    kernels: u32,
    kernel_name: [u8; NAME_BYTES],
}

const _: () = assert!(size_of::<Unended>() == 96);

impl Default for Unended {
    fn default() -> Self {
        Self {
            cmd: Default::default(),
            family: 0,
            index: 0,
            place: 0,
            submission: 0,
            kernel: 0,
            kernels: 0,
            kernel_name: [0; NAME_BYTES],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    Sent,
    Begun,
    Refused,
}

impl Unended {
    pub fn place(&self) -> Place {
        match self.place {
            1 => Place::Begun,
            2 => Place::Refused,
            _ => Place::Sent,
        }
    }

    pub fn kernel(&self) -> Option<(String, u32, u32)> {
        let name = self.kernel_name.split(|&byte| byte == 0).next().unwrap_or_default();
        (self.kernel != 0).then(|| (String::from_utf8_lossy(name).into_owned(), self.kernel, self.kernels))
    }
}

type List<T> = unsafe extern "system" fn(VkDevice, u32, *mut u32, *mut T) -> VkResult;
type Ended = unsafe extern "system" fn(VkDevice, VkSemaphore, *mut u64) -> VkResult;

fn nvk() -> Option<&'static VkContext> {
    VkContext::opened().filter(|ctx| ctx.driver_id == VK_DRIVER_ID_MESA_NVK)
}

fn listed<T: Default + Clone>(name: &std::ffi::CStr, most: usize) -> Vec<T> {
    let Some(ctx) = nvk() else {
        return Vec::new();
    };
    let Some(get) = (unsafe { load_device_fn::<List<T>>(ctx.inst.get_device_proc_addr, ctx.device, name) }) else {
        return Vec::new();
    };
    let mut out = vec![T::default(); most];
    let mut count = most as u32;
    let result = unsafe { get(ctx.device, size_of::<T>() as u32, &mut count, out.as_mut_ptr()) };
    out.truncate(if result == VK_SUCCESS { count as usize } else { 0 });
    out
}

pub fn queues() -> Vec<Queue> {
    listed(c"vkGetNvkReachPENGVIN", 16)
}

pub fn unended() -> Vec<Unended> {
    listed(c"vkGetNvkUnendedPENGVIN", 1024)
}

pub fn ended(semaphore: VkSemaphore) -> Option<u64> {
    let ctx = nvk()?;
    let get = unsafe {
        load_device_fn::<Ended>(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetNvkEndedValuePENGVIN")
    }?;
    let mut value = 0;
    let result = unsafe { get(ctx.device, semaphore, &mut value) };
    (result == VK_SUCCESS).then_some(value)
}
