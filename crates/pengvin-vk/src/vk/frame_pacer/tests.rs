use super::*;

#[test]
fn translates_vk_submit_info_with_timeline_semaphore_to_submit2() {
    let wait_sems = [11u64];
    let wait_stages = [0x0000_0400u32]; // COLOR_ATTACHMENT_OUTPUT
    let cmds = [22usize, 33usize];
    let sig_sems = [44u64];
    let wait_vals = [7u64];
    let sig_vals = [8u64];
    let timeline = VkTimelineSemaphoreSubmitInfo {
        sType: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        pNext: null(),
        waitSemaphoreValueCount: 1,
        pWaitSemaphoreValues: wait_vals.as_ptr(),
        signalSemaphoreValueCount: 1,
        pSignalSemaphoreValues: sig_vals.as_ptr(),
    };
    let submit = VkSubmitInfo {
        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
        pNext: (&raw const timeline).cast(),
        waitSemaphoreCount: 1,
        pWaitSemaphores: wait_sems.as_ptr(),
        pWaitDstStageMask: wait_stages.as_ptr(),
        commandBufferCount: 2,
        pCommandBuffers: cmds.as_ptr(),
        signalSemaphoreCount: 1,
        pSignalSemaphores: sig_sems.as_ptr(),
    };

    let translated =
        unsafe { translate_submit_info(&[submit]) }.expect("should translate timeline submit");
    assert_eq!(translated.len(), 1);
    let s2 = translated[0].view().raw();
    assert_eq!(s2.sType, VK_STRUCTURE_TYPE_SUBMIT_INFO_2);
    assert_eq!(s2.waitSemaphoreInfoCount, 1);
    assert_eq!(s2.commandBufferInfoCount, 2);
    assert_eq!(s2.signalSemaphoreInfoCount, 1);
    unsafe {
        assert_eq!((*s2.pWaitSemaphoreInfos).semaphore, 11);
        assert_eq!((*s2.pWaitSemaphoreInfos).value, 7);
        assert_eq!((*s2.pWaitSemaphoreInfos).stageMask, 0x0000_0400);
        assert_eq!((*s2.pCommandBufferInfos).commandBuffer, 22);
        assert_eq!((*s2.pCommandBufferInfos.add(1)).commandBuffer, 33);
        assert_eq!((*s2.pSignalSemaphoreInfos).semaphore, 44);
        assert_eq!((*s2.pSignalSemaphoreInfos).value, 8);
    }

    // Unknown pNext safely returns None so caller falls back to raw vkQueueSubmit.
    let unknown = BaseInStructure {
        s_type: 999_999,
        p_next: null(),
    };
    let bad = VkSubmitInfo {
        pNext: (&raw const unknown).cast(),
        ..submit
    };
    assert!(unsafe { translate_submit_info(&[bad]) }.is_none());
}
