CORE_CATEGORIES = ("metal_nut", "screw")

ALL_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

NON_GENERATABLE_DEFECTS = {"metal_nut": ("flip",)}

# Expected in the archive: train/good, test total, test defective, defect types.
EXPECTED_COUNTS = {
    "metal_nut": {
        "train_good": 220,
        "test_total": 115,
        "test_defective": 93,
        "defect_types": ("bent", "color", "flip", "scratch"),
    },
    "screw": {
        "train_good": 320,
        "test_total": 160,
        "test_defective": 119,
        "defect_types": (
            "manipulated_front",
            "scratch_head",
            "scratch_neck",
            "thread_side",
            "thread_top",
        ),
    },
}
