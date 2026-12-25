//! The launcher queries the device without opening it. Keep the requirements here
//! alongside the checks used to enable DLSSNR on the title's logical device.
use super::*;

pub(super) fn candidate(
    props: &VkPhysicalDeviceProperties,
    driver: u32,
    extensions: &HashMap<String, u32>,
) -> bool {
    super::super::host::driver_runs_neural_reconstruction(driver)
        && MenuFacts::resolve(props.vendor_id, props.device_id, "").rdna
            == super::super::host::Rdna::Rdna4
        && extensions.contains_key("VK_KHR_workgroup_memory_explicit_layout")
        && extensions.contains_key("VK_KHR_cooperative_matrix")
        && extensions.contains_key("VK_EXT_shader_float8")
}

pub(super) fn matrix_features(
    core: &vk::PhysicalDeviceVulkan11Features<'_>,
    coop: &vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'_>,
    float8: &VkExtensionFeatures,
) -> (bool, bool) {
    let matrix = coop.cooperative_matrix != 0
        && core.variable_pointers != 0
        && core.variable_pointers_storage_buffer != 0;
    (matrix, matrix && float8.enabled != 0 && float8.second != 0)
}

pub(super) fn supported(
    have_float8: bool,
    features: &VkPhysicalDeviceFeatures,
    v11: &vk::PhysicalDeviceVulkan11Features<'_>,
    v12: &vk::PhysicalDeviceVulkan12Features<'_>,
    v13: &vk::PhysicalDeviceVulkan13Features<'_>,
    workgroup: &vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR<'_>,
) -> bool {
    have_float8
        && features.shader_storage_image_extended_formats != 0
        && v11.storage_buffer16_bit_access != 0
        && v12.storage_buffer8_bit_access != 0
        && v12.shader_float16 != 0
        && v12.shader_int8 != 0
        && v12.vulkan_memory_model != 0
        && v13.subgroup_size_control != 0
        && workgroup.workgroup_memory_explicit_layout != 0
        && workgroup.workgroup_memory_explicit_layout8_bit_access != 0
        && workgroup.workgroup_memory_explicit_layout16_bit_access != 0
}

impl Selection {
    /// Probe the selected driver's features independently of model installation.
    pub fn supports_dlssnr(&self) -> Result<bool, VkError> {
        let device = self.card.device;
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut properties = VkPhysicalDeviceProperties2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            pNext: (&raw mut driver).cast(),
            properties: self.card.props,
        };
        unsafe { (self.inst.get_physical_device_properties2)(device, &mut properties) };
        let available = extensions(
            "vkEnumerateDeviceExtensionProperties",
            |count, out| unsafe {
                (self.inst.enumerate_device_extension_properties)(
                    device,
                    std::ptr::null(),
                    count,
                    out,
                )
            },
        )?;
        if !candidate(
            &properties.properties,
            driver.driver_id.as_raw() as u32,
            &available,
        ) {
            return Ok(false);
        }

        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut workgroup = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut float8 =
            VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT);
        v11.p_next = (&raw mut v12).cast();
        v12.p_next = (&raw mut v13).cast();
        v13.p_next = (&raw mut workgroup).cast();
        workgroup.p_next = (&raw mut coop).cast();
        coop.p_next = (&raw mut float8).cast();
        let mut features = VkPhysicalDeviceFeatures2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            pNext: (&raw mut v11).cast(),
            features: VkPhysicalDeviceFeatures::default(),
        };
        unsafe { (self.inst.get_physical_device_features2)(device, &mut features) };
        let (_, have_float8) = matrix_features(&v11, &coop, &float8);
        Ok(supported(
            have_float8,
            &features.features,
            &v11,
            &v12,
            &v13,
            &workgroup,
        ))
    }
}
