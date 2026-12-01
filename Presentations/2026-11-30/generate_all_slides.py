#!/usr/bin/env python3
"""
generate_all_slides.py
======================
Master IDE runner executing all five figure-generation scripts for the
November 30, 2026 Final DARPA Presentation in sequence and writing PNGs to:
  F:/Resilio/IMGS 890 Research/darpa/2026-11-30
"""

from generate_slide1_3em_volume_and_geom_mean import generate_slide1_figure
from generate_slide2_target_implantation_framework import generate_slide2_figure
from generate_slide3_sc3em_vs_original_sc import generate_slide3_figure
from generate_slide4_sc3em_vs_pyccd_benchmark import generate_slide4_figure
from generate_slide5_pop_synthesis_and_rocx import generate_slide5_figure


def main():
    print("=" * 72)
    print("GENERATING ALL 2026-11-30 DARPA PRESENTATION FIGURES")
    print("=" * 72)
    generate_slide1_figure()
    generate_slide2_figure()
    generate_slide3_figure()
    generate_slide4_figure()
    generate_slide5_figure()
    print("=" * 72)
    print("ALL 5 SLIDE FIGURES GENERATED SUCCESSFULLY!")
    print("=" * 72)


if __name__ == "__main__":
    main()
