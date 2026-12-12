#include <gtest/gtest.h>

#include <cmath>

#include "so101_hardware/servo_model.hpp"

using so101_hardware::ServoModel;
using so101_hardware::ServoModelParams;

namespace
{
constexpr double T = ServoModel::TICK;

ServoModelParams sticky()
{
  ServoModelParams p;
  p.kp = 20.0;
  p.vmax = 3.0;
  p.base = 6.0;
  p.kinetic = 0.3;
  p.delay = 0;
  return p;
}
}  // namespace

TEST(ServoModel, StaysBelowBreakaway)
{
  ServoModel s;
  s.reset(0.0);
  for (int i = 0; i < 100; ++i) {s.step(sticky(), 5 * T, 0.0, 0.01);}   // 5 < 6 ticks
  EXPECT_NEAR(s.read(), 0.0, 1e-12);
}

TEST(ServoModel, BreaksAwayAndSettlesNearGoal)
{
  ServoModel s;
  s.reset(0.0);
  for (int i = 0; i < 200; ++i) {s.step(sticky(), 40 * T, 0.0, 0.01);}
  EXPECT_NEAR(s.read(), 40 * T, 2.5 * T);   // stops within kinetic x breakaway (1.8) + read rounding
  EXPECT_FALSE(s.moving());
}

TEST(ServoModel, SlowRampSticksAndSlips)
{
  // 0.05 rad/s ramp: the joint moves in bursts, standing still in most cycles
  ServoModel s;
  s.reset(0.0);
  int still = 0;
  double prev = s.read();
  for (int i = 0; i < 300; ++i) {
    s.step(sticky(), 0.05 * 0.01 * i, 0.0, 0.01);
    if (std::abs(s.read() - prev) < 0.5 * T) {++still;}
    prev = s.read();
  }
  EXPECT_GT(still, 150);
  EXPECT_NEAR(s.read(), 0.05 * 0.01 * 299, 8 * T);   // keeps up within about a breakaway
}

TEST(ServoModel, GravityRaisesBreakawayAgainstLoad)
{
  auto p = sticky();
  p.base = 4.0;
  p.k = 1.5;
  ServoModel up, down;
  up.reset(0.0);
  down.reset(0.0);
  for (int i = 0; i < 100; ++i) {
    // the hardware's convention (friction_offset.hpp): breakaway = base - k x arm x direction, so with a
    // positive moment arm the negative direction is against gravity
    up.step(p, -10 * T, 6.0, 0.01);     // against gravity: 4 + 9 = 13 ticks > 10, stays
    down.step(p, 10 * T, 6.0, 0.01);    // with gravity: max(1, 4 - 9) = 1 tick, moves
  }
  EXPECT_NEAR(up.read(), 0.0, 1e-12);
  EXPECT_GT(down.read(), 8 * T);
}

TEST(ServoModel, ReadBackIsDelayed)
{
  auto p = sticky();
  p.base = 0.0;
  p.kp = 1e4;
  p.vmax = 100.0;
  p.delay = 2;
  ServoModel s;
  s.reset(0.0, p.delay);
  s.step(p, 100 * T, 0.0, 0.01);
  EXPECT_NEAR(s.read(), 0.0, 1e-12);   // still the old reading
  s.step(p, 100 * T, 0.0, 0.01);
  s.step(p, 100 * T, 0.0, 0.01);
  EXPECT_NEAR(s.read(), 100 * T, 1e-9);
}
