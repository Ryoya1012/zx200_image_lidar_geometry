#!/usr/bin/env python3

from pathlib import Path
import csv
import math
import re

import numpy as np


# ============================================================
# Configuration
# ============================================================

# 高精度interactive計測結果
MEASUREMENT_ROOT = Path(
    "/home/ryoyasato/ros2_ws/analysis/"
    "zx200_image_lidar_geometry_v1"
)

# 以前のラベル付きTPクリック結果
# TP名の割り当てにのみ使用する
REFERENCE_CLICK_DIR = Path(
    "/home/ryoyasato/ros2_ws/analysis/"
    "2026_07_30_all_generalization_validation"
)

OUTPUT_DIR = Path(
    "/home/ryoyasato/ros2_ws/analysis/"
    "zx200_image_lidar_geometry_accuracy"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# 古い粗いクリック結果と新しい高精度クリック結果が
# 同じinteractive_measurements.csvに含まれている場合、
# 同一trial・同一TPについて最後の測定値を採用する。
USE_LAST_MEASUREMENT_PER_TP = True


# 精密クリックと旧TPラベル位置との許容距離
LABEL_MATCH_THRESHOLD_PX = 40.0


# ============================================================
# Evaluation trials
#
# 08:59:44 is calibration/reference and therefore excluded
# from independent generalization statistics.
# ============================================================

INDEPENDENT_TRIALS = [
    "09_03_50",
    "09_07_51",
    "09_11_41",

    "14_07_22",
    "14_08_16",
    "14_11_41",
    "14_14_20",
    "14_17_11",

    "18_37_42",
    "18_43_03",
    "18_45_55",
    "18_48_53",
]


# ============================================================
# RTK-GNSS Ground Truth
#
# World coordinate:
# X = E
# Y = N
# Z = H
# ============================================================

RTK_POINTS = {

    "TP1_R": np.array(
        [21421.921, 14072.191, 28.779],
        dtype=np.float64
    ),

    "TP1_L": np.array(
        [21422.823, 14072.335, 28.734],
        dtype=np.float64
    ),

    "TP2_R": np.array(
        [21424.439, 14072.398, 28.632],
        dtype=np.float64
    ),

    "TP2_L": np.array(
        [21425.309, 14072.569, 28.623],
        dtype=np.float64
    ),

    "TP3_R": np.array(
        [21427.087, 14073.014, 28.643],
        dtype=np.float64
    ),

    "TP3_C": np.array(
        [21428.007, 14073.169, 28.679],
        dtype=np.float64
    ),

    "TP3_L": np.array(
        [21428.893, 14073.296, 28.742],
        dtype=np.float64
    ),

    "TP4_R": np.array(
        [21430.054, 14073.509, 28.686],
        dtype=np.float64
    ),

    "TP4_L": np.array(
        [21430.972, 14073.603, 28.714],
        dtype=np.float64
    ),

    "TP5_R": np.array(
        [21432.826, 14073.900, 28.725],
        dtype=np.float64
    ),

    "TP5_L": np.array(
        [21433.708, 14073.948, 28.688],
        dtype=np.float64
    ),
}


# ============================================================
# Utilities
# ============================================================

def rmse(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if len(values) == 0:
        return float("nan")

    return math.sqrt(
        float(
            np.mean(
                values**2
            )
        )
    )


def sample_sd(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if len(values) < 2:
        return float("nan")

    return float(
        np.std(
            values,
            ddof=1
        )
    )


def mean(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if len(values) == 0:
        return float("nan")

    return float(
        np.mean(values)
    )


def group_from_trial(trial):

    if trial.startswith("09_"):
        return "09:00"

    if trial.startswith("14_"):
        return "14:00"

    if trial.startswith("18_"):
        return "18:00"

    return "Other"


# ============================================================
# Read reference TP click labels
# ============================================================

def read_reference_clicks(trial):

    path = (
        REFERENCE_CLICK_DIR
        /
        f"{trial}_clicks.csv"
    )


    if not path.exists():

        return None, path


    clicks = {}


    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            clicks[
                row["name"]
            ] = np.array(
                [
                    float(row["u"]),
                    float(row["v"])
                ],
                dtype=np.float64
            )


    return clicks, path


# ============================================================
# Find interactive measurement logs
# ============================================================

def discover_measurement_logs():

    results = {}


    pattern = re.compile(
        r"(?P<trial>\d{2}_\d{2}_\d{2})_image(?P<image>\d+)"
    )


    for path in MEASUREMENT_ROOT.rglob(
        "interactive_measurements.csv"
    ):

        parent_name = path.parent.name

        match = pattern.search(
            parent_name
        )


        if match is None:
            continue


        trial = match.group(
            "trial"
        )


        if trial not in INDEPENDENT_TRIALS:
            continue


        results[
            trial
        ] = path


    return results


# ============================================================
# Read POINT measurements only
# ============================================================

def read_point_measurements(path):

    measurements = []


    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)


        for index, row in enumerate(reader):

            if row.get(
                "type",
                ""
            ) != "point":

                continue


            try:

                measurements.append(
                    {
                        "row_index":
                            index,

                        "u":
                            float(
                                row["u1"]
                            ),

                        "v":
                            float(
                                row["v1"]
                            ),

                        "E":
                            float(
                                row["E1"]
                            ),

                        "N":
                            float(
                                row["N1"]
                            ),

                        "H":
                            float(
                                row["H1"]
                            ),

                        "confidence":
                            row.get(
                                "confidence",
                                ""
                            ),

                        "plane_rms_mm":
                            float(
                                row["plane_rms_mm"]
                            )
                            if row.get(
                                "plane_rms_mm",
                                ""
                            )
                            else float("nan"),

                        "s2_s1":
                            float(
                                row["s2_s1"]
                            )
                            if row.get(
                                "s2_s1",
                                ""
                            )
                            else float("nan"),
                    }
                )

            except (
                ValueError,
                KeyError
            ):

                continue


    return measurements


# ============================================================
# Match precise measurement to TP label
#
# Old click CSV is used ONLY to identify the TP name.
# ============================================================

def assign_tp_labels(
    measurements,
    reference_clicks
):

    matched = []


    for measurement in measurements:

        p = np.array(
            [
                measurement["u"],
                measurement["v"]
            ],
            dtype=np.float64
        )


        best_name = None
        best_distance = float("inf")


        for name, ref_uv in reference_clicks.items():

            distance = float(
                np.linalg.norm(
                    p
                    -
                    ref_uv
                )
            )


            if distance < best_distance:

                best_distance = distance
                best_name = name


        if (
            best_name is None
            or
            best_distance
            >
            LABEL_MATCH_THRESHOLD_PX
        ):

            continue


        row = dict(
            measurement
        )

        row[
            "name"
        ] = best_name

        row[
            "label_match_distance_px"
        ] = best_distance


        matched.append(
            row
        )


    # --------------------------------------------------------
    # Same TP may have been measured multiple times.
    # Keep newest measurement for generalization statistics.
    # --------------------------------------------------------

    if USE_LAST_MEASUREMENT_PER_TP:

        latest = {}


        for row in matched:

            name = row[
                "name"
            ]

            latest[
                name
            ] = row


        matched = list(
            latest.values()
        )


    return matched


# ============================================================
# Calculate errors
# ============================================================

def calculate_errors(
    trial,
    matched
):

    rows = []


    for measurement in matched:

        name = measurement[
            "name"
        ]


        if name not in RTK_POINTS:
            continue


        estimate = np.array(
            [
                measurement["E"],
                measurement["N"],
                measurement["H"]
            ],
            dtype=np.float64
        )


        truth = RTK_POINTS[
            name
        ]


        error = (
            estimate
            -
            truth
        )


        horizontal_error = math.hypot(
            error[0],
            error[1]
        )


        error_3d = float(
            np.linalg.norm(
                error
            )
        )


        rows.append(
            {
                "trial":
                    trial,

                "time_group":
                    group_from_trial(
                        trial
                    ),

                "name":
                    name,

                "pixel_u":
                    measurement["u"],

                "pixel_v":
                    measurement["v"],

                "label_match_distance_px":
                    measurement[
                        "label_match_distance_px"
                    ],

                "estimated_E":
                    estimate[0],

                "estimated_N":
                    estimate[1],

                "estimated_H":
                    estimate[2],

                "rtk_E":
                    truth[0],

                "rtk_N":
                    truth[1],

                "rtk_H":
                    truth[2],

                "dE":
                    error[0],

                "dN":
                    error[1],

                "dH":
                    error[2],

                "horizontal_error":
                    horizontal_error,

                "error_3d":
                    error_3d,

                "confidence":
                    measurement[
                        "confidence"
                    ],

                "plane_rms_mm":
                    measurement[
                        "plane_rms_mm"
                    ],

                "s2_s1":
                    measurement[
                        "s2_s1"
                    ],
            }
        )


    return rows


# ============================================================
# Summary statistics
# ============================================================

def summarize(
    rows,
    label
):

    if len(rows) == 0:
        return None


    dE = np.asarray(
        [
            r["dE"]
            for r in rows
        ],
        dtype=np.float64
    )

    dN = np.asarray(
        [
            r["dN"]
            for r in rows
        ],
        dtype=np.float64
    )

    dH = np.asarray(
        [
            r["dH"]
            for r in rows
        ],
        dtype=np.float64
    )


    horizontal = np.asarray(
        [
            r["horizontal_error"]
            for r in rows
        ],
        dtype=np.float64
    )


    error3d = np.asarray(
        [
            r["error_3d"]
            for r in rows
        ],
        dtype=np.float64
    )


    return {

        "label":
            label,

        "N":
            len(rows),

        # -----------------------------------------------
        # Signed components:
        # Bias, sample SD, RMSE
        # -----------------------------------------------

        "bias_E_m":
            mean(dE),

        "sd_E_m":
            sample_sd(dE),

        "rmse_E_m":
            rmse(dE),

        "bias_N_m":
            mean(dN),

        "sd_N_m":
            sample_sd(dN),

        "rmse_N_m":
            rmse(dN),

        "bias_H_m":
            mean(dH),

        "sd_H_m":
            sample_sd(dH),

        "rmse_H_m":
            rmse(dH),

        # -----------------------------------------------
        # Positive distance errors:
        # report mean rather than calling it Bias
        # -----------------------------------------------

        "horizontal_mean_m":
            mean(horizontal),

        "horizontal_sd_m":
            sample_sd(horizontal),

        "horizontal_rmse_m":
            rmse(horizontal),

        "horizontal_max_m":
            float(
                np.max(
                    horizontal
                )
            ),

        "error3d_mean_m":
            mean(error3d),

        "error3d_sd_m":
            sample_sd(error3d),

        "error3d_rmse_m":
            rmse(error3d),

        "error3d_max_m":
            float(
                np.max(
                    error3d
                )
            ),
    }


# ============================================================
# Save CSV helper
# ============================================================

def save_dict_rows(
    path,
    rows
):

    if not rows:
        return


    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ============================================================
# Main
# ============================================================

measurement_logs = (
    discover_measurement_logs()
)


all_rows = []

trial_summaries = []


print()
print(
    "============================================================"
)

print(
    "ZX200 GLOBAL POSITION ACCURACY SUMMARY"
)

print(
    "============================================================"
)

print()


for trial in INDEPENDENT_TRIALS:

    if trial not in measurement_logs:

        print(
            f"{trial}: "
            f"measurement log NOT FOUND"
        )

        continue


    measurement_path = (
        measurement_logs[
            trial
        ]
    )


    reference_clicks, reference_path = (
        read_reference_clicks(
            trial
        )
    )


    if reference_clicks is None:

        print(
            f"{trial}: "
            f"reference TP click CSV NOT FOUND"
        )

        print(
            f"  expected: "
            f"{reference_path}"
        )

        continue


    measurements = (
        read_point_measurements(
            measurement_path
        )
    )


    matched = (
        assign_tp_labels(
            measurements,
            reference_clicks
        )
    )


    rows = (
        calculate_errors(
            trial,
            matched
        )
    )


    all_rows.extend(
        rows
    )


    summary = summarize(
        rows,
        trial
    )


    if summary is not None:

        trial_summaries.append(
            summary
        )


        print(
            f"{trial}: "
            f"N={summary['N']:2d}, "
            f"Bias(E,N,H)="
            f"("
            f"{summary['bias_E_m']:+.4f}, "
            f"{summary['bias_N_m']:+.4f}, "
            f"{summary['bias_H_m']:+.4f}"
            f") m, "
            f"3D RMS="
            f"{summary['error3d_rmse_m']:.4f} m"
        )


# ============================================================
# Time group summaries
# ============================================================

time_summaries = []


for time_group in [
    "09:00",
    "14:00",
    "18:00"
]:

    rows = [
        r
        for r in all_rows
        if r[
            "time_group"
        ] == time_group
    ]


    result = summarize(
        rows,
        time_group
    )


    if result is not None:

        time_summaries.append(
            result
        )


overall_summary = summarize(
    all_rows,
    "Overall"
)


# ============================================================
# Console summary
# ============================================================

print()
print(
    "============================================================"
)

print(
    "TIME-GROUP / OVERALL SUMMARY"
)

print(
    "============================================================"
)

print()


header = (
    f"{'Group':>10s}"
    f"{'N':>5s}"
    f"{'BiasE':>10s}"
    f"{'SD_E':>10s}"
    f"{'RMS_E':>10s}"
    f"{'BiasN':>10s}"
    f"{'SD_N':>10s}"
    f"{'RMS_N':>10s}"
    f"{'BiasH':>10s}"
    f"{'SD_H':>10s}"
    f"{'RMS_H':>10s}"
    f"{'3D RMS':>10s}"
)


print(
    header
)

print(
    "-" * len(header)
)


summary_to_print = list(
    time_summaries
)


if overall_summary is not None:

    summary_to_print.append(
        overall_summary
    )


for s in summary_to_print:

    print(
        f"{s['label']:>10s}"
        f"{s['N']:5d}"

        f"{s['bias_E_m']:10.4f}"
        f"{s['sd_E_m']:10.4f}"
        f"{s['rmse_E_m']:10.4f}"

        f"{s['bias_N_m']:10.4f}"
        f"{s['sd_N_m']:10.4f}"
        f"{s['rmse_N_m']:10.4f}"

        f"{s['bias_H_m']:10.4f}"
        f"{s['sd_H_m']:10.4f}"
        f"{s['rmse_H_m']:10.4f}"

        f"{s['error3d_rmse_m']:10.4f}"
    )


# ============================================================
# Save
# ============================================================

all_points_csv = (
    OUTPUT_DIR
    /
    "tp_validation_all_points.csv"
)


trial_summary_csv = (
    OUTPUT_DIR
    /
    "tp_validation_trial_summary.csv"
)


time_summary_csv = (
    OUTPUT_DIR
    /
    "tp_validation_time_summary.csv"
)


overall_summary_csv = (
    OUTPUT_DIR
    /
    "tp_validation_overall_summary.csv"
)


save_dict_rows(
    all_points_csv,
    all_rows
)


save_dict_rows(
    trial_summary_csv,
    trial_summaries
)


save_dict_rows(
    time_summary_csv,
    time_summaries
)


if overall_summary is not None:

    save_dict_rows(
        overall_summary_csv,
        [
            overall_summary
        ]
    )


print()
print(
    "============================================================"
)

print(
    "FILES"
)

print(
    "============================================================"
)

print()

print(
    all_points_csv
)

print(
    trial_summary_csv
)

print(
    time_summary_csv
)

print(
    overall_summary_csv
)

print()
