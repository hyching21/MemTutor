"""The authors' steered inference (src/pipelines/method/inference.py) with an extra prompt that asks
only for advice that can be carried out on the spot. Their files are not changed: the prompt is added
to their prompt table here, and chosen with prompt.version. Everything else stays the same.

Output: experiments/<task_name>/ppr10k/InternVL3_5-8B-HF/inference_feasible_prompt/dataset.jsonl

Usage (from project root, one GPU, about 10 minutes):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 bash scripts/schedule_python.sh \
      src/analysis/steering_direction/infer_new_prompt.py --config-name config_paper \
      prompt.version=inference_feasible_prompt task_name=steering_slider/dorth_m0p3 \
      activation_settings.steering_vector_file=experiments/steering_direction/slider_dorth/vectors/dorth_m0p3.pt
"""

from src.pipelines.method.input.prompts import USER_PROMPT

FEASIBLE = "inference_feasible_prompt"
USER_PROMPT[FEASIBLE] = USER_PROMPT["inference_prompt"] + """
Only include actions that the photographer or the people in the photo can do on the spot, such as changing the camera angle, distance or framing, moving or using an object that is already in the scene, or adjusting the pose, gaze or expression.
Keep every person in the photo, and keep the same place and the same clothes."""

if __name__ == "__main__":
    from dotenv import load_dotenv

    from src.pipelines.method.inference import main

    load_dotenv()
    main()
