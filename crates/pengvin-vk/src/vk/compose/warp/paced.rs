use super::*;
use crate::vk::dlssg::Generation;
use pengvin_win32::look::Origin;

struct Endpoint {
    frame: u64,
    camera: Camera,
    origin: Origin,
    delta: [f32; 2],
}

pub(crate) struct Paced {
    pass: Pass,
    last: Option<Endpoint>,
}

pub(crate) struct Pair<'a> {
    pass: &'a Pass,
    camera: Camera,
    previous: [f32; 2],
    current: [f32; 2],
    depth: VkImageView,
    hud: VkImageView,
}

impl Paced {
    pub fn new(composer: &Composer, extent: VkExtent2D) -> Result<Self, VkError> {
        Ok(Self { pass: Pass::new(composer, extent, true)?, last: None })
    }

    pub fn sample(
        &mut self,
        frame: u64,
        generation: &Generation,
        planes: &[Plane],
        over: &Over,
    ) -> Option<Pair<'_>> {
        let last = self.last.take();
        let (origin, depth) = generation.warp_inputs()?;
        let hud = over.cached_view()?;
        let camera =
            Camera::from_frame(generation.values, origin.player, self.pass.aspect(planes)?)?;
        let previous = last
            .filter(|p| {
                p.frame.checked_add(1) == Some(frame)
                    && origin.same_capture(p.origin)
                    && camera.continuous(&p.camera)
            })
            .map_or([0.0; 2], |p| p.delta);
        let current = camera.bounded(origin.latest()?);
        self.last = Some(Endpoint { frame, camera, origin, delta: current });
        Some(Pair { pass: &self.pass, camera, previous, current, depth, hud })
    }
}

impl Pair<'_> {
    pub fn draw(
        &self,
        composer: &Composer,
        cmd: VkCommandBuffer,
        target: (VkImage, VkImageView),
        scene: VkImageView,
        remaining: f32,
    ) -> bool {
        let delta = std::array::from_fn(|i| {
            self.current[i] * (1.0 - remaining) + self.previous[i] * remaining
        });
        if delta == [0.0; 2] {
            return false;
        }
        let transform = self.camera.project_turn(delta, None);
        self.pass.draw(composer, cmd, target, [scene, self.hud, self.depth, scene], transform);
        true
    }
}
