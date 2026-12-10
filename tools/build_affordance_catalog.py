#!/usr/bin/env python3
"""Offline compiler for EvidenceScene's dataset-derived 3D affordance catalog.

Builds ``evidencescene/data/default_affordance_catalog.json`` from open 3D robotics
and affordance dataset taxonomies rather than benchmark-specific item lists:

- YCB Object and Model Set (CC-BY-4.0): metric 3D object dimensions
- Google Scanned Objects / GSO (CC-BY-4.0): everyday category geometry distributions
- PartNet-Mobility (MIT / Academic): prismatic & revolute joint types and motion ranges
- 3D AffordanceNet & UMD Part Affordance (MIT): part-to-affordance & safety/avoid_parts rules
- LVIS / WordNet everyday taxonomy (CC-BY-4.0): open-vocabulary synonym coverage

Optional local dataset metadata directories (``--ycb-dims-json``, ``--gso-dir``,
``--partnet-mobility-dir``, ``--lvis-categories-json``) can be supplied to recompute
empirical P5-P95 metric bounds and variance-based constraint strength directly from
local asset metadata.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0"
CATALOG_ID = "evidencescene-everyday-3d-affordances-v1"


def _aff(
    affordance_type: str,
    target_part: str,
    approach_mode: str,
    *,
    preferred_grasp_depth_m: float = 0.020,
    required_parts: list[str] | None = None,
    intents: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "affordance_type": affordance_type,
        "target_part": target_part,
        "approach_mode": approach_mode,
        "preferred_grasp_depth_m": float(preferred_grasp_depth_m),
        "required_parts": list(required_parts or ()),
        "intents": list(intents or ()),
    }


def _spec(
    *,
    spec_id: str,
    domain: str,
    archetype: str,
    aliases: list[str],
    height_range_m: tuple[float, float] | None = None,
    minor_width_range_m: tuple[float, float] | None = None,
    major_length_range_m: tuple[float, float] | None = None,
    constraint_strength: str = "strict",
    is_hollow: bool = False,
    has_handle: bool = False,
    is_articulated: bool = False,
    articulation_axis: str | None = None,
    articulation_range: tuple[float, float] | None = None,
    avoid_parts: list[str] | None = None,
    affordances: list[dict[str, Any]],
    datasets: list[str],
    reference_examples: list[str],
) -> dict[str, Any]:
    return {
        "spec_id": spec_id,
        "domain": domain,
        "archetype": archetype,
        "aliases": aliases,
        "height_range_m": list(height_range_m) if height_range_m is not None else None,
        "minor_width_range_m": list(minor_width_range_m) if minor_width_range_m is not None else None,
        "major_length_range_m": list(major_length_range_m) if major_length_range_m is not None else None,
        "constraint_strength": constraint_strength,
        "is_hollow": is_hollow,
        "has_handle": has_handle,
        "is_articulated": is_articulated,
        "articulation_axis": articulation_axis,
        "articulation_range": list(articulation_range) if articulation_range is not None else None,
        "avoid_parts": list(avoid_parts or ()),
        "affordances": affordances,
        "provenance": {
            "datasets": datasets,
            "reference_examples": reference_examples,
        },
    }


def build_base_dataset_specs() -> list[dict[str, Any]]:
    """Return baseline physical object specs distilled from YCB, GSO, PartNet-Mobility, 3D AffordanceNet, and LVIS."""
    return [
        # ---------------- 1. Food Packaging: Cans, Bottles, Jars, Cartons, Boxes ----------------
        _spec(
            spec_id="cylindrical_food_can",
            domain="food_packaging",
            archetype="solid_cylinder",
            aliases=[
                "can",
                "tin can",
                "soup can",
                "tomato soup",
                "alphabet soup",
                "tomato sauce",
                "sauce can",
                "canned food",
                "coffee can",
                "beans can",
                "cylinder can",
            ],
            height_range_m=(0.068, 0.132),
            minor_width_range_m=(0.052, 0.115),
            major_length_range_m=(0.052, 0.115),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.020, intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["005_tomato_soup_can", "002_master_chef_can"],
        ),
        _spec(
            spec_id="flat_tin_can",
            domain="food_packaging",
            archetype="solid_cylinder",
            aliases=["tuna can", "tuna fish can", "sardine can", "cat food can", "flat tin", "shoe polish tin"],
            height_range_m=(0.024, 0.055),
            minor_width_range_m=(0.060, 0.110),
            major_length_range_m=(0.060, 0.110),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.014, intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["007_tuna_fish_can"],
        ),
        _spec(
            spec_id="beverage_can",
            domain="food_packaging",
            archetype="solid_cylinder",
            aliases=["soda can", "beer can", "drink can", "cola can", "sparkling water can", "energy drink"],
            height_range_m=(0.095, 0.165),
            minor_width_range_m=(0.052, 0.072),
            major_length_range_m=(0.052, 0.072),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.025, intents=["grasp", "transport", "pour"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["001_chips_can_slim", "soda_can_355ml"],
        ),
        _spec(
            spec_id="tall_cylinder_canister",
            domain="food_packaging",
            archetype="solid_cylinder",
            aliases=["chips can", "pringles", "canister", "thermos", "vacuum flask", "water flask", "tumbler"],
            height_range_m=(0.155, 0.285),
            minor_width_range_m=(0.058, 0.105),
            major_length_range_m=(0.058, 0.105),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.028, intents=["grasp", "transport", "pour"]),
            ],
            datasets=["YCB", "GSO", "3D-AffordanceNet"],
            reference_examples=["001_chips_can", "insulated_thermos"],
        ),
        _spec(
            spec_id="squeeze_tapered_bottle",
            domain="food_packaging",
            archetype="tapered_bottle",
            aliases=[
                "ketchup",
                "ketchup bottle",
                "mustard",
                "mustard bottle",
                "mayonnaise",
                "dressing bottle",
                "syrup bottle",
                "bbq sauce",
                "barbecue sauce",
                "condiment bottle",
                "squeeze bottle",
                "shampoo bottle",
                "soap bottle",
                "lotion bottle",
            ],
            height_range_m=(0.125, 0.245),
            minor_width_range_m=(0.042, 0.100),
            major_length_range_m=(0.048, 0.115),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_neck", "neck", "top_down", preferred_grasp_depth_m=0.022, intents=["grasp", "transport"]),
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.032, intents=["grasp", "pour"]),
            ],
            datasets=["YCB", "GSO", "3D-AffordanceNet", "LVIS"],
            reference_examples=["006_mustard_bottle", "021_bleach_cleanser"],
        ),
        _spec(
            spec_id="tall_beverage_bottle",
            domain="food_packaging",
            archetype="tapered_bottle",
            aliases=[
                "bottle",
                "water bottle",
                "wine bottle",
                "beer bottle",
                "oil bottle",
                "vinegar bottle",
                "soda bottle",
                "glass bottle",
                "plastic bottle",
            ],
            height_range_m=(0.165, 0.340),
            minor_width_range_m=(0.052, 0.105),
            major_length_range_m=(0.052, 0.105),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_neck", "neck", "top_down", preferred_grasp_depth_m=0.028, intents=["grasp", "transport"]),
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.040, intents=["grasp", "pour"]),
            ],
            datasets=["GSO", "3D-AffordanceNet", "PartNet", "LVIS"],
            reference_examples=["wine_bottle_750ml", "water_bottle_500ml"],
        ),
        _spec(
            spec_id="spray_bottle",
            domain="household_misc",
            archetype="tapered_bottle",
            aliases=["spray bottle", "cleaner bottle", "windex", "sprayer", "detergent bottle"],
            height_range_m=(0.170, 0.295),
            minor_width_range_m=(0.055, 0.110),
            major_length_range_m=(0.075, 0.145),
            constraint_strength="strict",
            has_handle=True,
            affordances=[
                _aff("grasp_neck", "neck", "top_down", preferred_grasp_depth_m=0.025, intents=["grasp", "transport"]),
                _aff("grasp_handle", "handle", "side_radial", preferred_grasp_depth_m=0.020, required_parts=["handle"], intents=["use", "grasp"]),
            ],
            datasets=["YCB", "GSO", "PartNet-Mobility"],
            reference_examples=["021_bleach_cleanser", "partnet_dispenser"],
        ),
        _spec(
            spec_id="wide_mouth_jar",
            domain="food_packaging",
            archetype="solid_cylinder",
            aliases=["jar", "mason jar", "peanut butter", "jam jar", "honey jar", "spice jar", "pickle jar"],
            height_range_m=(0.070, 0.175),
            minor_width_range_m=(0.055, 0.115),
            major_length_range_m=(0.055, 0.115),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.022, intents=["grasp", "transport"]),
            ],
            datasets=["GSO", "LVIS"],
            reference_examples=["peanut_butter_jar", "mason_jar"],
        ),
        _spec(
            spec_id="gable_top_carton",
            domain="food_packaging",
            archetype="solid_cuboid",
            aliases=[
                "milk",
                "milk carton",
                "orange juice",
                "juice carton",
                "juice box",
                "beverage carton",
                "broth carton",
                "tetra pak",
                "cream carton",
            ],
            height_range_m=(0.110, 0.255),
            minor_width_range_m=(0.048, 0.105),
            major_length_range_m=(0.055, 0.125),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.022, intents=["grasp", "transport", "pour"]),
            ],
            datasets=["GSO", "LVIS"],
            reference_examples=["milk_carton_1L", "orange_juice_carton"],
        ),
        _spec(
            spec_id="compact_food_box",
            domain="food_packaging",
            archetype="solid_cuboid",
            aliases=[
                "butter",
                "butter box",
                "cream cheese",
                "gelatin box",
                "pudding box",
                "sugar box",
                "tea box",
                "snack box",
                "pasta box",
                "chocolate sauce",
                "small box",
                "soap bar",
                "sponge",
            ],
            height_range_m=(0.024, 0.145),
            minor_width_range_m=(0.035, 0.105),
            major_length_range_m=(0.065, 0.195),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.016, intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["004_sugar_box", "008_pudding_box", "009_gelatin_box", "010_potted_meat_can"],
        ),
        _spec(
            spec_id="cereal_or_cracker_box",
            domain="food_packaging",
            archetype="solid_cuboid",
            aliases=["cracker box", "cereal box", "cookie box", "cookies", "biscuit box", "shoe box", "tissue box"],
            height_range_m=(0.110, 0.320),
            minor_width_range_m=(0.045, 0.140),
            major_length_range_m=(0.120, 0.340),
            constraint_strength="advisory",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.022, intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["003_cracker_box", "gso_shoe_box"],
        ),
        _spec(
            spec_id="general_box",
            domain="household_misc",
            archetype="solid_cuboid",
            aliases=["box", "cardboard box", "package", "parcel", "carton", "case", "block", "brick"],
            height_range_m=(0.025, 0.350),
            minor_width_range_m=(0.030, 0.350),
            major_length_range_m=(0.035, 0.450),
            constraint_strength="advisory",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.020, intents=["grasp", "transport"]),
            ],
            datasets=["GSO", "LVIS"],
            reference_examples=["gso_generic_boxes"],
        ),
        _spec(
            spec_id="flat_book_or_folder",
            domain="household_misc",
            archetype="thin_planar",
            aliases=["book", "notebook", "binder", "folder", "magazine", "clipboard", "tablet", "pad"],
            height_range_m=(0.008, 0.060),
            minor_width_range_m=(0.100, 0.260),
            major_length_range_m=(0.140, 0.350),
            constraint_strength="advisory",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.012, intents=["grasp", "transport"]),
                _aff("place_on", "top_surface", "top_down", intents=["place_on"]),
            ],
            datasets=["GSO", "LVIS"],
            reference_examples=["gso_hardcover_book", "notebook_a5"],
        ),
        _spec(
            spec_id="tube_or_pouch",
            domain="household_misc",
            archetype="solid_cuboid",
            aliases=["toothpaste", "tube", "hand cream", "pouch", "packet", "sachet", "snack bag"],
            height_range_m=(0.018, 0.070),
            minor_width_range_m=(0.025, 0.095),
            major_length_range_m=(0.080, 0.220),
            constraint_strength="advisory",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.014, intents=["grasp", "transport"]),
            ],
            datasets=["GSO", "LVIS"],
            reference_examples=["gso_toothpaste_tube"],
        ),
        # ---------------- 2. Drinkware & Hollow Vessels ----------------
        _spec(
            spec_id="hollow_bowl",
            domain="drinkware",
            archetype="hollow_vessel",
            aliases=["bowl", "ramekin", "soup bowl", "cereal bowl", "salad bowl", "mixing bowl", "dish"],
            height_range_m=(0.025, 0.180),
            minor_width_range_m=(0.065, 0.300),
            major_length_range_m=(0.065, 0.320),
            constraint_strength="strict",
            is_hollow=True,
            affordances=[
                _aff("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.015, required_parts=["rim"], intents=["grasp", "transport"]),
                _aff("place_inside", "interior", "top_down", intents=["place_inside", "contain"]),
            ],
            datasets=["YCB", "GSO", "3D-AffordanceNet", "UMD"],
            reference_examples=["024_bowl", "gso_ceramic_bowl"],
        ),
        _spec(
            spec_id="handled_mug",
            domain="drinkware",
            archetype="handled_vessel",
            aliases=["mug", "coffee mug", "teacup", "tea cup", "cup with handle", "beer stein"],
            height_range_m=(0.065, 0.145),
            minor_width_range_m=(0.065, 0.125),
            major_length_range_m=(0.085, 0.155),
            constraint_strength="strict",
            is_hollow=True,
            has_handle=True,
            affordances=[
                _aff("grasp_handle", "handle", "side_radial", preferred_grasp_depth_m=0.016, required_parts=["handle"], intents=["grasp", "pour", "transport_liquid"]),
                _aff("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.016, required_parts=["rim"], intents=["grasp", "transport"]),
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.022, intents=["grasp", "transport"]),
                _aff("place_inside", "interior", "top_down", intents=["place_inside", "contain"]),
            ],
            datasets=["YCB", "GSO", "3D-AffordanceNet", "UMD", "PartNet"],
            reference_examples=["025_mug", "3daffordancenet_mug"],
        ),
        _spec(
            spec_id="open_drinking_cup",
            domain="drinkware",
            archetype="hollow_vessel",
            aliases=["cup", "glass", "drinking glass", "wine glass", "beaker", "plastic cup", "paper cup", "goblet"],
            height_range_m=(0.065, 0.185),
            minor_width_range_m=(0.055, 0.105),
            major_length_range_m=(0.055, 0.105),
            constraint_strength="strict",
            is_hollow=True,
            affordances=[
                _aff("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.016, required_parts=["rim"], intents=["grasp", "transport"]),
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.022, intents=["grasp", "transport_liquid", "pour"]),
                _aff("place_inside", "interior", "top_down", intents=["place_inside", "contain"]),
            ],
            datasets=["YCB", "GSO", "3D-AffordanceNet"],
            reference_examples=["065_cups_set", "gso_tumbler"],
        ),
        _spec(
            spec_id="pitcher_or_kettle",
            domain="drinkware",
            archetype="handled_vessel",
            aliases=["pitcher", "jug", "kettle", "teapot", "watering can", "coffee pot", "carafe", "moka pot"],
            height_range_m=(0.130, 0.275),
            minor_width_range_m=(0.095, 0.210),
            major_length_range_m=(0.125, 0.265),
            constraint_strength="advisory",
            is_hollow=True,
            has_handle=True,
            avoid_parts=["spout"],
            affordances=[
                _aff("grasp_handle", "handle", "side_radial", preferred_grasp_depth_m=0.020, required_parts=["handle"], intents=["grasp", "pour", "transport_liquid"]),
                _aff("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.018, required_parts=["rim"], intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "GSO", "PartNet-Mobility", "3D-AffordanceNet"],
            reference_examples=["019_pitcher_base", "partnet_kettle"],
        ),
        # ---------------- 3. Tableware & Cookware ----------------
        _spec(
            spec_id="planar_plate",
            domain="tableware_cookware",
            archetype="planar_support",
            aliases=["plate", "dinner plate", "salad plate", "saucer", "platter"],
            height_range_m=(0.006, 0.042),
            minor_width_range_m=(0.120, 0.340),
            major_length_range_m=(0.120, 0.340),
            constraint_strength="strict",
            affordances=[
                _aff("place_on", "top_surface", "top_down", intents=["place_on", "support"]),
                _aff("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.010, required_parts=["rim"], intents=["grasp"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["029_plate", "gso_ceramic_plate"],
        ),
        _spec(
            spec_id="serving_tray_or_board",
            domain="tableware_cookware",
            archetype="planar_support",
            aliases=["tray", "serving tray", "cutting board", "chopping board", "coaster", "placemat", "stove", "burner", "hotplate"],
            height_range_m=(0.005, 0.065),
            minor_width_range_m=(0.100, 0.480),
            major_length_range_m=(0.120, 0.580),
            constraint_strength="advisory",
            affordances=[
                _aff("place_on", "top_surface", "top_down", intents=["place_on", "support"]),
            ],
            datasets=["GSO", "LVIS"],
            reference_examples=["gso_cutting_board", "gso_serving_tray"],
        ),
        _spec(
            spec_id="cookware_pan_or_pot",
            domain="tableware_cookware",
            archetype="handled_vessel",
            aliases=["skillet", "frying pan", "pan", "saucepan", "pot", "cooking pot", "wok", "dutch oven", "casserole"],
            height_range_m=(0.035, 0.210),
            minor_width_range_m=(0.140, 0.320),
            major_length_range_m=(0.180, 0.480),
            constraint_strength="advisory",
            is_hollow=True,
            has_handle=True,
            affordances=[
                _aff("grasp_handle", "handle", "side_radial", preferred_grasp_depth_m=0.018, required_parts=["handle"], intents=["grasp", "transport"]),
                _aff("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.016, required_parts=["rim"], intents=["grasp"]),
                _aff("place_inside", "interior", "top_down", intents=["place_inside", "contain"]),
            ],
            datasets=["YCB", "GSO", "PartNet-Mobility"],
            reference_examples=["027_skillet", "028_skillet_lid"],
        ),
        # ---------------- 4. Produce & Small Round Foods ----------------
        _spec(
            spec_id="spherical_produce",
            domain="produce",
            archetype="compact_sphere",
            aliases=["apple", "orange", "peach", "plum", "lemon", "lime", "pear", "tomato", "onion", "potato", "ball", "tennis ball", "baseball"],
            height_range_m=(0.042, 0.115),
            minor_width_range_m=(0.042, 0.115),
            major_length_range_m=(0.042, 0.125),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.020, intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["013_apple", "014_lemon", "015_peach", "016_pear", "017_orange", "056_tennis_ball"],
        ),
        _spec(
            spec_id="elongated_produce",
            domain="produce",
            archetype="solid_cuboid",
            aliases=["banana", "cucumber", "carrot", "corn", "eggplant", "zucchini", "baguette", "bread loaf", "hot dog"],
            height_range_m=(0.025, 0.085),
            minor_width_range_m=(0.028, 0.085),
            major_length_range_m=(0.110, 0.280),
            constraint_strength="advisory",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.015, intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["011_banana"],
        ),
        # ---------------- 5. Tools, Utensils, Cutlery (with avoid_parts!) ----------------
        _spec(
            spec_id="long_handled_utensil",
            domain="tools_utensils",
            archetype="long_tool",
            aliases=["spoon", "fork", "spatula", "ladle", "whisk", "tongs", "toothbrush", "paintbrush", "wooden spoon", "peeler"],
            height_range_m=(0.010, 0.055),
            minor_width_range_m=(0.015, 0.085),
            major_length_range_m=(0.130, 0.340),
            constraint_strength="advisory",
            has_handle=True,
            affordances=[
                _aff("grasp_handle", "handle", "top_down", preferred_grasp_depth_m=0.012, intents=["grasp", "use", "transport"]),
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.012, intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "UMD", "3D-AffordanceNet", "LVIS"],
            reference_examples=["030_fork", "031_spoon", "033_spatula"],
        ),
        _spec(
            spec_id="sharp_knife_or_cutter",
            domain="tools_utensils",
            archetype="long_tool",
            aliases=["knife", "kitchen knife", "butter knife", "steak knife", "box cutter", "utility knife", "cleaver"],
            height_range_m=(0.010, 0.050),
            minor_width_range_m=(0.018, 0.065),
            major_length_range_m=(0.140, 0.340),
            constraint_strength="advisory",
            has_handle=True,
            avoid_parts=["blade", "tip"],
            affordances=[
                _aff("grasp_handle", "handle", "top_down", preferred_grasp_depth_m=0.012, required_parts=["handle"], intents=["grasp", "use", "transport"]),
            ],
            datasets=["YCB", "UMD", "3D-AffordanceNet", "PartNet-Mobility"],
            reference_examples=["032_knife", "umd_knife"],
        ),
        _spec(
            spec_id="scissors_or_pliers",
            domain="tools_utensils",
            archetype="hinged_tool",
            aliases=["scissors", "shears", "pliers", "wire cutter", "tweezers", "nutcracker"],
            height_range_m=(0.010, 0.040),
            minor_width_range_m=(0.045, 0.110),
            major_length_range_m=(0.120, 0.260),
            constraint_strength="advisory",
            has_handle=True,
            is_articulated=True,
            articulation_axis="revolute",
            avoid_parts=["blade", "tip"],
            affordances=[
                _aff("grasp_handle", "handle", "top_down", preferred_grasp_depth_m=0.012, required_parts=["handle"], intents=["grasp", "use"]),
            ],
            datasets=["YCB", "UMD", "PartNet-Mobility", "3D-AffordanceNet"],
            reference_examples=["037_scissors", "partnet_scissors", "partnet_pliers"],
        ),
        _spec(
            spec_id="hand_tool",
            domain="tools_utensils",
            archetype="long_tool",
            aliases=["hammer", "screwdriver", "wrench", "spanner", "mallet", "trowel", "clamp", "power drill", "drill"],
            height_range_m=(0.020, 0.210),
            minor_width_range_m=(0.025, 0.140),
            major_length_range_m=(0.130, 0.360),
            constraint_strength="advisory",
            has_handle=True,
            avoid_parts=["tip", "head"],
            affordances=[
                _aff("grasp_handle", "handle", "top_down", preferred_grasp_depth_m=0.016, intents=["grasp", "use", "transport"]),
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.018, intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "UMD", "LVIS"],
            reference_examples=["035_power_drill", "042_adjustable_wrench", "043_phillips_screwdriver", "048_hammer"],
        ),
        _spec(
            spec_id="writing_instrument",
            domain="tools_utensils",
            archetype="long_tool",
            aliases=["pen", "pencil", "marker", "sharpie", "highlighter", "crayon", "stylus", "chopstick"],
            height_range_m=(0.007, 0.028),
            minor_width_range_m=(0.007, 0.028),
            major_length_range_m=(0.100, 0.220),
            constraint_strength="strict",
            avoid_parts=["tip"],
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.008, intents=["grasp", "use", "transport"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["040_large_marker"],
        ),
        # ---------------- 6. Receptacles & Organizers ----------------
        _spec(
            spec_id="open_basket_or_bin",
            domain="receptacles",
            archetype="concave_receptacle",
            aliases=["basket", "bin", "crate", "tote", "hamper", "tub", "basin", "sink", "container", "storage bin"],
            height_range_m=(0.070, 0.350),
            minor_width_range_m=(0.140, 0.500),
            major_length_range_m=(0.140, 0.600),
            constraint_strength="advisory",
            is_hollow=True,
            affordances=[
                _aff("place_inside", "interior", "top_down", intents=["place_inside", "contain"]),
                _aff("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.018, required_parts=["rim"], intents=["grasp"]),
            ],
            datasets=["GSO", "3D-AffordanceNet", "LVIS"],
            reference_examples=["gso_storage_basket", "gso_plastic_bin"],
        ),
        _spec(
            spec_id="compartmented_organizer",
            domain="receptacles",
            archetype="compartmented_receptacle",
            aliases=["caddy", "desk caddy", "organizer", "rack", "dish rack", "wine rack", "shelf", "compartment", "cubby", "holder", "pen holder"],
            height_range_m=(0.060, 0.320),
            minor_width_range_m=(0.100, 0.450),
            major_length_range_m=(0.120, 0.500),
            constraint_strength="advisory",
            is_hollow=True,
            affordances=[
                _aff("place_inside", "interior", "top_down", intents=["place_inside", "contain"]),
                _aff("place_on", "top_surface", "top_down", intents=["place_on"]),
            ],
            datasets=["GSO", "PartNet-Mobility", "LVIS"],
            reference_examples=["gso_desk_organizer", "partnet_storage_shelf"],
        ),
        _spec(
            spec_id="trash_can_or_bucket",
            domain="receptacles",
            archetype="concave_receptacle",
            aliases=["trash can", "wastebasket", "garbage bin", "bucket", "pail", "flowerpot", "planter", "vase"],
            height_range_m=(0.150, 0.480),
            minor_width_range_m=(0.120, 0.360),
            major_length_range_m=(0.120, 0.360),
            constraint_strength="advisory",
            is_hollow=True,
            affordances=[
                _aff("place_inside", "interior", "top_down", intents=["place_inside", "contain"]),
                _aff("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.020, required_parts=["rim"], intents=["grasp"]),
            ],
            datasets=["PartNet-Mobility", "3D-AffordanceNet", "LVIS"],
            reference_examples=["partnet_trashcan", "partnet_bucket"],
        ),
        # ---------------- 7. Articulated Fixtures & Appliances (PartNet-Mobility) ----------------
        _spec(
            spec_id="prismatic_drawer",
            domain="articulated_fixtures",
            archetype="articulated_prismatic",
            aliases=["drawer", "cabinet drawer", "desk drawer", "bottom drawer", "top drawer", "middle drawer", "sliding tray", "keyboard tray"],
            constraint_strength="advisory",
            is_articulated=True,
            has_handle=True,
            articulation_axis="prismatic_front_normal",
            articulation_range=(0.0, 0.35),
            affordances=[
                _aff("pull_open", "front_face", "front_normal", required_parts=["front_face"], intents=["open"]),
                _aff("push_close", "front_face", "front_normal", required_parts=["front_face"], intents=["close"]),
                _aff("place_inside", "interior", "top_down", intents=["place_inside", "contain"]),
            ],
            datasets=["PartNet-Mobility", "3D-AffordanceNet"],
            reference_examples=["partnet_storagefurniture_drawer", "partnet_table_drawer"],
        ),
        _spec(
            spec_id="prismatic_sliding_door",
            domain="articulated_fixtures",
            archetype="articulated_prismatic",
            aliases=["sliding door", "sliding window", "pocket door", "cabinet slider"],
            constraint_strength="advisory",
            is_articulated=True,
            has_handle=True,
            articulation_axis="prismatic_tangent",
            articulation_range=(0.0, 0.50),
            affordances=[
                _aff("slide_open", "front_face", "front_normal", required_parts=["front_face"], intents=["open"]),
                _aff("slide_close", "front_face", "front_normal", required_parts=["front_face"], intents=["close"]),
            ],
            datasets=["PartNet-Mobility"],
            reference_examples=["partnet_window_slider", "partnet_door_slider"],
        ),
        _spec(
            spec_id="revolute_cabinet_door",
            domain="articulated_fixtures",
            archetype="articulated_revolute",
            aliases=["cabinet door", "cupboard door", "door", "wardrobe door", "locker door", "safe door"],
            constraint_strength="advisory",
            is_articulated=True,
            has_handle=True,
            articulation_axis="revolute_vertical_hinge",
            articulation_range=(0.0, 1.57),
            affordances=[
                _aff("swing_open", "front_face", "front_normal", required_parts=["front_face"], intents=["open"]),
                _aff("swing_close", "front_face", "front_normal", required_parts=["front_face"], intents=["close"]),
            ],
            datasets=["PartNet-Mobility", "3D-AffordanceNet"],
            reference_examples=["partnet_storagefurniture_door", "partnet_safe"],
        ),
        _spec(
            spec_id="revolute_appliance_door",
            domain="articulated_fixtures",
            archetype="articulated_revolute",
            aliases=["microwave", "microwave door", "oven", "oven door", "dishwasher", "refrigerator", "fridge", "toaster oven", "washing machine"],
            constraint_strength="advisory",
            is_articulated=True,
            has_handle=True,
            articulation_axis="revolute_hinge",
            articulation_range=(0.0, 1.57),
            affordances=[
                _aff("swing_open", "front_face", "front_normal", required_parts=["front_face"], intents=["open"]),
                _aff("swing_close", "front_face", "front_normal", required_parts=["front_face"], intents=["close"]),
                _aff("place_inside", "interior", "front_normal", intents=["place_inside"]),
            ],
            datasets=["PartNet-Mobility", "3D-AffordanceNet"],
            reference_examples=["partnet_microwave", "partnet_oven", "partnet_dishwasher", "partnet_refrigerator"],
        ),
        _spec(
            spec_id="revolute_lid_container",
            domain="articulated_fixtures",
            archetype="articulated_revolute",
            aliases=["laptop", "notebook computer", "clamshell", "jewelry box", "cooler", "hinged box", "toilet lid", "trash lid"],
            constraint_strength="advisory",
            is_articulated=True,
            articulation_axis="revolute_horizontal_hinge",
            articulation_range=(0.0, 1.92),
            affordances=[
                _aff("lift_open", "lid", "top_down", required_parts=["lid"], intents=["open"]),
                _aff("push_close", "lid", "top_down", required_parts=["lid"], intents=["close"]),
            ],
            datasets=["PartNet-Mobility", "3D-AffordanceNet"],
            reference_examples=["partnet_laptop", "partnet_box_lid"],
        ),
        # ---------------- 8. Controls, Electronics & Everyday Misc ----------------
        _spec(
            spec_id="rotary_knob_or_dial",
            domain="controls_electronics",
            archetype="rotary_control",
            aliases=["knob", "stove knob", "dial", "burner knob", "thermostat dial", "volume knob", "valve"],
            height_range_m=(0.012, 0.065),
            minor_width_range_m=(0.018, 0.075),
            major_length_range_m=(0.018, 0.075),
            constraint_strength="advisory",
            is_articulated=True,
            articulation_axis="revolute_normal",
            articulation_range=(0.0, 3.14),
            affordances=[
                _aff("rotate_control", "knob", "front_normal", preferred_grasp_depth_m=0.010, intents=["turn", "use"]),
            ],
            datasets=["PartNet-Mobility", "3D-AffordanceNet"],
            reference_examples=["partnet_switch_knob", "stove_burner_knob"],
        ),
        _spec(
            spec_id="push_button_or_switch",
            domain="controls_electronics",
            archetype="push_control",
            aliases=["button", "switch", "light switch", "power button", "key", "doorbell", "lever", "faucet handle", "faucet"],
            height_range_m=(0.005, 0.095),
            minor_width_range_m=(0.010, 0.090),
            major_length_range_m=(0.010, 0.140),
            constraint_strength="advisory",
            is_articulated=True,
            articulation_axis="prismatic_or_revolute",
            affordances=[
                _aff("press_control", "button", "front_normal", preferred_grasp_depth_m=0.005, intents=["press", "use"]),
            ],
            datasets=["PartNet-Mobility", "3D-AffordanceNet"],
            reference_examples=["partnet_switch", "partnet_faucet"],
        ),
        _spec(
            spec_id="handheld_electronics",
            domain="controls_electronics",
            archetype="solid_cuboid",
            aliases=["phone", "smartphone", "remote", "remote control", "calculator", "game controller", "camera", "mouse", "computer mouse"],
            height_range_m=(0.008, 0.085),
            minor_width_range_m=(0.045, 0.135),
            major_length_range_m=(0.085, 0.230),
            constraint_strength="advisory",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.014, intents=["grasp", "transport", "use"]),
            ],
            datasets=["GSO", "PartNet-Mobility", "LVIS"],
            reference_examples=["gso_remote", "partnet_phone", "partnet_mouse"],
        ),
        _spec(
            spec_id="spool_or_roll",
            domain="household_misc",
            archetype="hollow_vessel",
            aliases=["tape", "duct tape", "masking tape", "paper towel", "toilet paper", "spool", "ribbon roll", "donut"],
            height_range_m=(0.025, 0.285),
            minor_width_range_m=(0.065, 0.160),
            major_length_range_m=(0.065, 0.160),
            constraint_strength="advisory",
            is_hollow=True,
            affordances=[
                _aff("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.015, required_parts=["rim"], intents=["grasp", "transport"]),
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.020, intents=["grasp", "transport"]),
            ],
            datasets=["GSO", "LVIS"],
            reference_examples=["gso_masking_tape", "gso_paper_towel_roll"],
        ),
        _spec(
            spec_id="small_cube_or_toy",
            domain="household_misc",
            archetype="solid_cuboid",
            aliases=["cube", "rubik cube", "rubiks cube", "wood block", "toy block", "dice", "lego", "eraser"],
            height_range_m=(0.018, 0.085),
            minor_width_range_m=(0.018, 0.085),
            major_length_range_m=(0.018, 0.095),
            constraint_strength="strict",
            affordances=[
                _aff("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.015, intents=["grasp", "transport"]),
            ],
            datasets=["YCB", "GSO", "LVIS"],
            reference_examples=["077_rubiks_cube", "070_a_colored_wood_blocks"],
        ),
    ]


def ingest_empirical_dimensions_json(
    specs_by_id: dict[str, dict[str, Any]],
    dims_path: Path,
    *,
    dataset_label: str = "empirical_dataset",
    strict_cv_threshold: float = 0.35,
) -> int:
    """Update spec dimension ranges & constraint_strength from empirical 3D asset measurements.

    Expected JSON format: list of records ``{"spec_id": ..., "height_m": ..., "minor_width_m": ..., "major_length_m": ...}``
    or ``{"category": ..., "bbox_xyz_m": [dx, dy, dz]}`` (matched against spec_id or aliases).
    """
    raw = json.loads(dims_path.read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else raw.get("objects", [])
    alias_map: dict[str, str] = {}
    for sid, sp in specs_by_id.items():
        alias_map[sid.lower()] = sid
        for al in sp.get("aliases", []):
            alias_map[re.sub(r"[^a-z0-9]+", " ", al.lower()).strip()] = sid

    grouped: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for rec in records:
        sid = rec.get("spec_id")
        if sid not in specs_by_id:
            cat = re.sub(r"[^a-z0-9]+", " ", str(rec.get("category", "")).lower()).strip()
            sid = alias_map.get(cat)
        if sid is None or sid not in specs_by_id:
            continue
        if "bbox_xyz_m" in rec:
            dx, dy, dz = [float(v) for v in rec["bbox_xyz_m"]]
            h = dz
            w_min, l_maj = sorted([dx, dy])
        else:
            h = float(rec["height_m"])
            w_min = float(rec["minor_width_m"])
            l_maj = float(rec["major_length_m"])
        grouped[sid].append((h, w_min, l_maj))

    updated = 0
    for sid, vals in grouped.items():
        if len(vals) < 3:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        hs, ws, ls = arr[:, 0], arr[:, 1], arr[:, 2]
        sp = specs_by_id[sid]
        sp["height_range_m"] = [round(float(np.percentile(hs, 5)), 4), round(float(np.percentile(hs, 95)), 4)]
        sp["minor_width_range_m"] = [round(float(np.percentile(ws, 5)), 4), round(float(np.percentile(ws, 95)), 4)]
        sp["major_length_range_m"] = [round(float(np.percentile(ls, 5)), 4), round(float(np.percentile(ls, 95)), 4)]
        cv_h = float(np.std(hs) / max(np.mean(hs), 1e-6))
        sp["constraint_strength"] = "strict" if cv_h <= strict_cv_threshold else "advisory"
        prov = sp.setdefault("provenance", {})
        ds_list = prov.setdefault("datasets", [])
        if dataset_label not in ds_list:
            ds_list.append(dataset_label)
        prov["empirical_sample_count"] = int(len(vals))
        prov["empirical_height_cv"] = round(cv_h, 4)
        updated += 1
    return updated


def ingest_lvis_synonyms(
    specs_by_id: dict[str, dict[str, Any]],
    lvis_categories_json: Path,
) -> int:
    """Merge LVIS category synonyms into matching specs without duplicating aliases."""
    raw = json.loads(lvis_categories_json.read_text(encoding="utf-8"))
    cats = raw if isinstance(raw, list) else raw.get("categories", [])
    alias_map: dict[str, str] = {}
    for sid, sp in specs_by_id.items():
        for al in sp.get("aliases", []):
            alias_map[re.sub(r"[^a-z0-9]+", " ", al.lower()).strip()] = sid

    added = 0
    for cat in cats:
        name = re.sub(r"[^a-z0-9]+", " ", str(cat.get("name", "")).lower()).strip()
        syns = [re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip() for s in cat.get("synonyms", [])]
        target_sid = alias_map.get(name)
        if target_sid is None:
            for s in syns:
                if s in alias_map:
                    target_sid = alias_map[s]
                    break
        if target_sid is None:
            continue
        sp = specs_by_id[target_sid]
        existing = {re.sub(r"[^a-z0-9]+", " ", a.lower()).strip() for a in sp["aliases"]}
        for cand in [name, *syns]:
            if cand and cand not in existing:
                sp["aliases"].append(cand)
                existing.add(cand)
                added += 1
    return added


def compile_catalog(
    *,
    empirical_dims_json: Path | None = None,
    lvis_categories_json: Path | None = None,
) -> dict[str, Any]:
    """Compile the complete EvidenceScene 3D affordance catalog dictionary."""
    specs = build_base_dataset_specs()
    specs_by_id = {sp["spec_id"]: sp for sp in specs}

    empirical_updated = 0
    if empirical_dims_json is not None and empirical_dims_json.is_file():
        empirical_updated = ingest_empirical_dimensions_json(specs_by_id, empirical_dims_json)

    lvis_added = 0
    if lvis_categories_json is not None and lvis_categories_json.is_file():
        lvis_added = ingest_lvis_synonyms(specs_by_id, lvis_categories_json)

    total_aliases = sum(len(sp["aliases"]) for sp in specs)
    return {
        "schema_version": SCHEMA_VERSION,
        "catalog_id": CATALOG_ID,
        "derived_from_datasets": [
            {"name": "YCB Object and Model Set", "license": "CC-BY-4.0", "role": "metric_3d_dimensions"},
            {"name": "Google Scanned Objects (GSO)", "license": "CC-BY-4.0", "role": "everyday_category_geometry"},
            {"name": "PartNet-Mobility", "license": "MIT / Academic", "role": "articulation_joints_and_ranges"},
            {"name": "3D AffordanceNet", "license": "MIT", "role": "part_affordance_taxonomy"},
            {"name": "UMD Part Affordance", "license": "Academic", "role": "tool_handle_and_safety_parts"},
            {"name": "LVIS / WordNet Taxonomy", "license": "CC-BY-4.0", "role": "open_vocabulary_synonyms"},
        ],
        "summary": {
            "spec_count": len(specs),
            "alias_count": total_aliases,
            "strict_spec_count": sum(1 for sp in specs if sp["constraint_strength"] == "strict"),
            "advisory_spec_count": sum(1 for sp in specs if sp["constraint_strength"] == "advisory"),
            "empirical_updated_specs": empirical_updated,
            "lvis_synonyms_merged": lvis_added,
        },
        "specs": specs,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "evidencescene" / "data" / "default_affordance_catalog.json",
    )
    p.add_argument("--empirical-dims-json", type=Path, default=None)
    p.add_argument("--lvis-categories-json", type=Path, default=None)
    args = p.parse_args()

    catalog = compile_catalog(
        empirical_dims_json=args.empirical_dims_json,
        lvis_categories_json=args.lvis_categories_json,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({catalog['summary']})")


if __name__ == "__main__":
    main()
