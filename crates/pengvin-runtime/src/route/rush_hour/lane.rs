use super::{
    APPROACH, DEPARTURE, LAUNCH, Native, Natives, PARK, Ped, Point, World, call, distance, flag,
    nearby, road,
};

const STEP: f32 = 0.08;
const SAMPLES: usize = 26;
const MISSION: u32 = 7;

struct Pending {
    car: Ped,
    height: f32,
    gap: f32,
}

pub(super) struct Lane {
    original: Ped,
    next: f32,
    cars: Vec<(Ped, [f32; 3])>,
    pending: Vec<Pending>,
    pub(super) cleared: std::collections::HashSet<Ped>,
}

impl Lane {
    pub(super) fn new(n: &Natives<'_>) -> Self {
        Self {
            original: call(n, Native::LastVehicle, &[], 2),
            next: 0.,
            cars: Vec::with_capacity(48),
            pending: Vec::new(),
            cleared: Default::default(),
        }
    }

    pub(super) fn reserve(
        &mut self,
        n: &Natives<'_>,
        ped: Ped,
        first: Ped,
        getaway: Option<Ped>,
        t: f32,
    ) {
        for Pending { car, height, gap } in self.pending.drain(..) {
            let removed =
                !flag(n, Native::DoesEntityExist, &car) || n.coords(car)[2] < height - 30.;
            if removed {
                self.cleared.insert(car);
            }
            tracing::info!(t, gap, removed, "Rush hour: lane");
        }
        if t < self.next
            || !((DEPARTURE - 2.0..PARK).contains(&t)
                || (LAUNCH - 2.0..super::DURATION).contains(&t))
        {
            return;
        }
        self.next = t + STEP;
        let route = std::array::from_fn::<_, SAMPLES, _>(|i| {
            let time = t + i as f32 * STEP;
            road(if t < APPROACH {
                time.clamp(DEPARTURE, PARK)
            } else {
                time.max(LAUNCH)
            })
        });
        self.cars.clear();
        let mut scout = ped;
        for ahead in [Some(SAMPLES / 2), Some(SAMPLES - 1), None] {
            nearby(n, scout, Native::NearbyVehicles, |other| {
                if other != first
                    && Some(other) != getaway
                    && other != self.original
                    && !self.cars.iter().any(|&(id, _)| id == other)
                {
                    self.cars.push((other, n.coords(other)));
                }
            });
            let Some(index) = ahead else {
                break;
            };
            let goal = route[index].at;
            let mut best = distance(n.coords(scout), goal);
            let mut driver = None;
            for &(car, pos) in &self.cars {
                let d = distance(pos, goal);
                if d < best {
                    let next = call(n, Native::DriverOfVehicle, &car, 2);
                    if next != [0; 2] && next != scout && flag(n, Native::DoesEntityExist, &next) {
                        best = d;
                        driver = Some(next);
                    }
                }
            }
            let Some(next) = driver else { break };
            scout = next;
        }
        for &(other, pos) in &self.cars {
            if !flag(n, Native::DoesEntityExist, &other) {
                continue;
            }
            let velocity = crate::route::unpack(call(
                n,
                Native::GetEntityVelocity,
                &[other[0], other[1], u32::MAX as u64],
                2,
            ));
            if intercepts(&route, pos, velocity) && ambient(n, ped, other) {
                let [x, y, z] = pos;
                let [xy, below] = super::vector([x, y, z - 65.]);
                call(
                    n,
                    Native::SetEntityCoordsNoOffsetDeferred,
                    &[other[0], other[1], xy, below, 1, 1, 0, super::f(-1.)],
                    0,
                );
                self.pending.push(Pending {
                    car: other,
                    height: z,
                    gap: distance(route[0].at, pos),
                });
            }
        }
    }
}

fn intercepts(route: &[Point], [x, y, z]: [f32; 3], [vx, vy, vz]: [f32; 3]) -> bool {
    route.iter().enumerate().any(|(i, p)| {
        let dt = i as f32 * STEP;
        if (z + dt * vz - p.at[2]).abs() > 3. {
            return false;
        }
        let dx = x + dt * vx - p.at[0];
        let dy = y + dt * vy - p.at[1];
        if dx * dx + dy * dy > 100. {
            return false;
        }
        let [u, v] = p.velocity;
        let speed = u.hypot(v);
        if speed < 1. {
            return dx.hypot(dy) < 4.5;
        }
        let along = (dx * u + dy * v) / speed;
        let lateral = (dy * u - dx * v) / speed;
        (-5.5..9.).contains(&along) && lateral.abs() < 2.95
    })
}

fn ambient(n: &Natives<'_>, ped: Ped, car: Ped) -> bool {
    let mission = |entity: Ped| call(n, Native::PopulationType, &entity, 1)[0] as u32 == MISSION;
    if mission(car) {
        return false;
    }
    let seats = call(n, Native::PassengerCapacity, &car, 1)[0] as i32;
    if !(0..=48).contains(&seats) {
        return false;
    }
    for seat in -1..seats {
        let person = call(n, Native::SeatOccupant, &[car[0], car[1], seat as u64], 2);
        if person == [0; 2] || !flag(n, Native::DoesEntityExist, &person) {
            continue;
        }
        if person == ped || flag(n, Native::IsPlayer, &person) || mission(person) {
            return false;
        }
    }
    true
}
