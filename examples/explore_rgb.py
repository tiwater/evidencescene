"""Run the installed RGB exploration command from the source checkout."""
from evidencescene.explore_rgb import (MODEL, REVISION, SAM_MODEL, SAM_REVISION, detect_view,
                                       generate_for_image, ground_matches, load_florence,
                                       load_sam_predictor, main, write_evidence_view)


if __name__ == "__main__":
    main()
