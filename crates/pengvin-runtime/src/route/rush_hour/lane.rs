use super::{
    APPROACH, DEPARTURE, LAUNCH, Native, Natives, PARK, Ped, Point, World, call, cells, distance,
    f, flag, nearby, on_foot, pursuit, road,
};

const STEP: f32 = 0.08;
const SAMPLES: usize = 26;
const MISSION: u32 = 7;
const PACE: f32 = 0.2;
const PACES: usize = 21;
const HALTS: usize = 8;

struct Pending {
    car: Ped,
    height: f32,
    gap: f32,
}

struct Halt {
    car: Ped,
    from: [f32; 3],
    metres: f32,
}

pub(super) struct Lane {
    original: Ped,
    next: f32,
    looks: f32,
    halts: Vec<Halt>,
    cars: Vec<(Ped, [f32; 3])>,
    pending: Vec<Pending>,
    pub(super) cleared: std::collections::HashSet<Ped>,
}

impl Lane {
    pub(super) fn new(n: &Natives<'_>) -> Self {
        Self {
            original: call(n, Native::LastVehicle, &[], 2),
            next: 0.,
            looks: -super::WARMUP,
            halts: Vec::with_capacity(HALTS),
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
        let own = [Some(first), getaway];
        self.cars.clear();
        self.list(n, ped, own);
        let mut scout = ped;
        for index in [SAMPLES / 2, SAMPLES - 1] {
            let Some(next) = self.driver_near(n, scout, route[index].at) else {
                break;
            };
            scout = next;
            self.list(n, scout, own);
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
                self.pending.push(lift(n, other, pos, route[0].at));
            }
        }
    }

    pub(super) fn cross(
        &mut self,
        n: &Natives<'_>,
        ped: Ped,
        at: [f32; 3],
        first: Ped,
        getaway: Option<Ped>,
        t: f32,
    ) {
        if t < self.looks {
            return;
        }
        self.looks = t + STEP;
        let own = [Some(first), getaway];
        let [x, y, z] = at;
        self.cars.clear();
        self.list(n, ped, own);
        for goal in [
            [x + 40., y, z],
            [x - 40., y, z],
            [x, y + 40., z],
            [x, y - 40., z],
        ] {
            if let Some(driver) = self.driver_near(n, ped, goal) {
                self.list(n, driver, own);
            }
        }
        let way = way(t, at);
        let mut stops = Vec::new();
        for &(other, pos) in &self.cars {
            if distance(pos, at) > 70. || !flag(n, Native::DoesEntityExist, &other) {
                continue;
            }
            let car = Car::read(n, other, pos);
            let halted = self.halts.iter().any(|halt| halt.car == other);
            if let Some(metres) = car.room(&way, halted) {
                stops.push((metres, other, pos, car.speed));
            } else if car.blocks(&way) && ambient(n, ped, other) {
                self.pending.push(lift(n, other, pos, at));
            }
        }
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        stops.truncate(HALTS);
        self.halts.retain(|halt| {
            let stays = stops.iter().any(|stop| stop.1 == halt.car);
            if !stays {
                call(n, Native::ResumeVehicle, &halt.car, 0);
            }
            stays
        });
        for (metres, car, pos, speed) in stops {
            let halt = match self.halts.iter_mut().find(|halt| halt.car == car) {
                Some(halt) => {
                    let metres = distance(halt.from, pos) + metres;
                    if metres > halt.metres - 0.5 {
                        continue;
                    }
                    halt.metres = metres;
                    halt
                }
                None => {
                    tracing::info!(t, metres, kmh = speed * 3.6, "Rush hour: a car stops");
                    self.halts.push(Halt {
                        car,
                        from: pos,
                        metres,
                    });
                    self.halts.last_mut().unwrap()
                }
            };
            let args = [car[0], car[1], f(halt.metres), u64::from(u32::MAX), 0, 0];
            call(n, Native::HaltVehicle, &args, 0);
        }
    }

    pub(super) fn resume(&mut self, n: &Natives<'_>) {
        for halt in self.halts.drain(..) {
            call(n, Native::ResumeVehicle, &halt.car, 0);
        }
    }

    fn list(&mut self, n: &Natives<'_>, near: Ped, own: [Option<Ped>; 2]) {
        nearby(n, near, Native::NearbyVehicles, |other| {
            if !own.contains(&Some(other))
                && other != self.original
                && !self.cars.iter().any(|&(id, _)| id == other)
            {
                self.cars.push((other, n.coords(other)));
            }
        });
    }

    fn driver_near(&self, n: &Natives<'_>, from: Ped, goal: [f32; 3]) -> Option<Ped> {
        let mut best = distance(n.coords(from), goal);
        let mut driver = None;
        for &(car, pos) in &self.cars {
            let d = distance(pos, goal);
            if d < best {
                let next = call(n, Native::DriverOfVehicle, &car, 2);
                if next != [0; 2] && next != from && flag(n, Native::DoesEntityExist, &next) {
                    best = d;
                    driver = Some(next);
                }
            }
        }
        driver
    }
}

fn lift(n: &Natives<'_>, car: Ped, pos: [f32; 3], from: [f32; 3]) -> Pending {
    let [x, y, z] = pos;
    let [xy, below] = super::vector([x, y, z - 65.]);
    call(
        n,
        Native::SetEntityCoordsNoOffsetDeferred,
        &[car[0], car[1], xy, below, 1, 1, 0, f(-1.)],
        0,
    );
    Pending {
        car,
        height: z,
        gap: distance(from, pos),
    }
}

fn way(t: f32, at: [f32; 3]) -> [[f32; 3]; PACES] {
    let leg = if t < PARK - 1. {
        on_foot
    } else {
        pursuit::target
    };
    let now = leg(t);
    std::array::from_fn(|i| {
        let ahead = i as f32 * PACE;
        let to = leg(t + ahead);
        let off = (1. - ahead / 2.).max(0.);
        std::array::from_fn(|k| to[k] + (at[k] - now[k]) * off)
    })
}

struct Car {
    at: [f32; 3],
    forward: [f32; 2],
    speed: f32,
    front: f32,
    rear: f32,
    side: f32,
}

impl Car {
    fn read(n: &Natives<'_>, car: Ped, at: [f32; 3]) -> Self {
        let mut low = cells(&[]);
        let mut high = cells(&[]);
        let model = call(n, Native::GetEntityModel, &car, 1)[0] & 0xffff_ffff;
        let corners = [low.0.as_mut_ptr() as u64, high.0.as_mut_ptr() as u64];
        call(
            n,
            Native::ModelDimensions,
            &[model, corners[0], corners[1]],
            0,
        );
        let corner = |c: &crate::script_hook::Cells| crate::route::unpack([c.0[0], c.0[1]]);
        let ([left, back, _], [right, front, _]) = (corner(&low), corner(&high));
        let [vx, vy, _] = crate::route::unpack(call(
            n,
            Native::GetEntityVelocity,
            &[car[0], car[1], u32::MAX as u64],
            2,
        ));
        let (s, c) = n.heading(car).sin_cos();
        let speed = vx.hypot(vy);
        let backwards = speed > 0.5 && vy * c - vx * s < 0.;
        let (front, rear) = if backwards {
            (-back, front)
        } else {
            (front, -back)
        };
        Self {
            at,
            forward: if speed > 0.5 {
                [vx / speed, vy / speed]
            } else {
                [-s, c]
            },
            speed,
            front: front.max(1.),
            rear: rear.max(1.),
            side: right.max(-left).max(0.5),
        }
    }

    fn sees(&self, to: [f32; 3]) -> Option<(f32, f32)> {
        let [x, y, z] = std::array::from_fn(|i| to[i] - self.at[i]);
        let [u, v] = self.forward;
        (z.abs() < 3.).then_some((x * u + y * v, (y * u - x * v).abs()))
    }

    fn room(&self, way: &[[f32; 3]], halted: bool) -> Option<f32> {
        if !halted && self.speed < 0.5 {
            return None;
        }
        let mut meets = halted;
        let mut nearest = f32::INFINITY;
        for (i, &to) in way.iter().enumerate() {
            let Some((along, aside)) = self.sees(to) else {
                continue;
            };
            let gap = along - self.front;
            if gap < -0.3 || aside > self.side + 1.2 {
                continue;
            }
            nearest = nearest.min(gap);
            if !halted {
                let when = i as f32 * PACE;
                let reaches = (gap - 1.) / self.speed - 0.7;
                let clears = (along + self.rear + 1.) / self.speed + 0.7;
                meets |= (reaches..clears).contains(&when);
            }
        }
        (meets && nearest.is_finite()).then_some((nearest - 1.6).max(0.))
    }

    fn blocks(&self, way: &[[f32; 3]]) -> bool {
        self.speed < 0.5
            && way.iter().take(16).any(|&to| {
                self.sees(to).is_some_and(|(along, aside)| {
                    (-self.rear - 0.3..self.front + 0.3).contains(&along) && aside < self.side + 0.3
                })
            })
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
