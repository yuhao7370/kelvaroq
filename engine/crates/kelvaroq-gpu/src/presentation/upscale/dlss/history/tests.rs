// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

use super::*;

fn dispatch(frame: u64) -> Dispatched {
    let jitter = [0x3f41_3fa9, 0x3f11_e10d].map(|step| {
        0.5 - f32::from_bits(step)
            .mul_add((frame % 32) as f32, 0.5)
            .fract()
    });
    Dispatched {
        depth: std::ptr::null(),
        vectors: std::ptr::null(),
        render: [1280, 720],
        upscale: [2560, 1440],
        vectors_scale: [1.0; 2],
        jitter,
        reset: false,
        planes: [100.0, 0.1],
        fov: 60.0_f32.to_radians(),
        depth_inverted: true,
        vectors_jittered: false,
        vectors_at_output: false,
    }
}

fn sample(frame: u64) -> Sample {
    let mut matrix = [[0.0; 4]; 4];
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    matrix[3][0] = frame as f32;
    let camera = Camera {
        matrix,
        near: 0.1,
        far: 100.0,
        fov_degrees: 60.0,
        aspect: 16.0 / 9.0,
    };
    Sample::new(frame, [1, 2, 3, 4], &dispatch(frame), 18.0, camera).unwrap()
}

#[test]
fn performance_reprojection_requires_matching_motion_and_depth_inputs() {
    let before = sample(31);
    let mut now = sample(32);
    let delta = |s: &Sample, discard| {
        super::super::lighting::history_delta(discard, s, Some(&before))
    };
    assert_eq!(
        delta(&now, false),
        Some([0, 1].map(|i| now.jitter[i] - before.jitter[i]))
    );
    assert_eq!(delta(&now, true), None);
    now.resources[1] += 1;
    assert_eq!(delta(&now, false), None);
    now = sample(32);
    now.camera.fov_degrees += 1.0;
    assert_eq!(delta(&now, false), None);
    now = sample(32);
    now.camera.matrix[3][0] += 5.0;
    assert_eq!(delta(&now, false), None);
    now = sample(32);
    now.phase = 2;
    assert_eq!(delta(&now, false), None);
    assert_eq!(delta(&sample(33), false), None);
}

#[test]
fn separated_resets_and_swaps_still_discard_history() {
    let history = History(Some(Mutex::default()));
    for frame in 27..=40 {
        let reset = matches!(frame, 27 | 30 | 33 | 37 | 38 | 39 | 40);
        let swapped = frame == 36;
        history.evaluate(
            reset,
            swapped,
            || Some(sample(frame)),
            |discard| {
                assert_eq!(discard, swapped || (reset && frame != 40), "frame {frame}");
                0
            },
        );
    }
}

#[test]
fn performance_jitter_matches_the_32_sample_cycle() {
    let performance = |j| phase_at([1280, 720], [2560, 1440], j);
    assert_eq!(performance([0.0; 2]), Some((0, 32)));
    // Last sample captured from the 1280x720 -> 2560x1440 dispatch.
    let last = [f32::from_bits(0xbecd_6b00), f32::from_bits(0x3eab_7ec0)];
    assert_eq!(performance(last), Some((31, 32)));
    assert_eq!(phase_at([1280, 720], [1920, 1080], last), None);
    for i in 0..32 {
        assert_eq!(performance(dispatch(i).jitter), Some((i as u32, 32)));
    }
    assert_eq!(performance([0.25, -0.25]), None);
    assert_eq!(performance([f32::NAN, 0.0]), None);
}

#[test]
fn both_axes_must_match_a_supported_scale() {
    let first = |r| phase_at(r, [1920, 1080], [0.0; 2]);
    assert_eq!(first([1920, 1080]), Some((0, 8)));
    assert_eq!(first([1280, 720]), Some((0, 18)));
    assert_eq!(first([960, 540]), Some((0, 32)));
    assert_eq!(first([960, 539]), None);
    assert_eq!(first([959, 540]), None);
    assert_eq!(first([0, 0]), None);
}
