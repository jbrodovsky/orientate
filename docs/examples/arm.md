# Robot arm

A planar two-link arm moves between two joint configurations. Guidance plans in joint space
within limits below the arm's own, and a tracker with feedforward follows it.

```sh
cargo run -p orientate-examples --example two_link_arm -- --figure
```

![Joint angles: both joints start and stop together](figures/arm_joints.svg)
![The end effector's path bows away from the straight chord](figures/arm_end_effector.svg)

A straight line in joint space is not a straight line for the end effector. If you need one, plan
it in the workspace and apply inverse kinematics, which is outside orientate's scope.
