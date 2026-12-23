# S6 sprung articulation
**Purpose.** Give a hinge / slide the spring that holds its photographed rest pose and brings it back (self-closing door, sprung lid). The part library (twin/parts) has no joint stiffness.
**Input.** MJCF with the joint (from S2 / S5: state `objects[].joints[]`), rest angle from the photo, optional closing time.
**Output.** `stiffness`, `damping`, `springref` on the joint (MJCF + state `objects[].joints[]`, role physics; readers build_mjcf, S3). Units N m/rad, N m s/rad, rad.
**Functions.** `sprung.joint_inertia`, `gravity_load`, `fit_spring(I, q_rest, gravity, t_close, zeta)`, `fit_from_ringdown`, `sprung_variant(xml, joint, q_rest, t_close)`, `apply_to_mjcf`, `ringdown(xml, joint, q_start)` (period, envelope tau, overshoot, settle time), `state_patch`; entry `skill.run({"op": "spring", "door", "target"}, work_dir)`; CLI `cli.py fit | ringdown`.
**Closed form.** k = I (5.83 / t_close)^2, c = 2 zeta sqrt(k I), springref = q_rest - gravity / k (gravity = generalised gravity force at rest).
**Pass check.** Ringdown period = 2 pi sqrt(I / k), envelope tau = 2 I / c, critically damped return inside 2 % by t_close, rest pose held under gravity.
**Limits / common failures.** The kind "sprung" is not chosen here: this builds the variant, S3 tests it against the photo. Without a measured closing time t_close = 1.5 s (prior) -> provenance prior_estimated. springref is written in the MJCF's own angle unit (degrees unless `<compiler angle="radian">`); state stays in rad. Friction loss and latch are not modelled.
