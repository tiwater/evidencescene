"""Export a synthetic 3D mesh and spatial query from one in-process revision."""
import argparse
from pathlib import Path

from evidencescene.spatial_export import export, export_entity, run_shared_surface_demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run_shared_surface_demo(parser.parse_args().output)


if __name__ == "__main__":
    main()
