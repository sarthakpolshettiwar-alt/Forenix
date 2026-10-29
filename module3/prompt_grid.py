"""
module3/prompt_grid.py

Generates a programmatic grid of ~300 varied portrait prompts covering:
- Age: child, teenager, young adult, adult, middle-aged, senior, elderly
- Gender: woman, man, person
- Ethnicity: East Asian, South Asian, African, Caucasian, Hispanic, Middle Eastern, Southeast Asian
- Expression: smiling, neutral, thoughtful, laughing, confident, calm
- Lighting: natural window light, studio Rembrandt, golden hour, overcast diffused, cinematic rim
- Background: minimalist studio, blurred living room, city bokeh, park bokeh, textured wall

No real names. Produces deterministic prompts for F2 (SD-Turbo) and F3 (SD1.5).
"""

import itertools
import random

AGES = [
    "a young adult",
    "a person in their late 20s",
    "an adult in their mid 30s",
    "a middle-aged person in their 40s",
    "a mature person in their 50s",
    "a senior person in their 60s"
]

GENDERS = ["woman", "man", "person"]

ETHNICITIES = [
    "East Asian",
    "South Asian",
    "Black",
    "Caucasian",
    "Hispanic",
    "Middle Eastern",
    "Southeast Asian"
]

EXPRESSIONS = [
    "gentle warm smile",
    "neutral calm expression",
    "serious thoughtful gaze",
    "joyful candid expression",
    "confident relaxed look",
    "subtle slight grin"
]

LIGHTINGS = [
    "soft natural window lighting",
    "studio portrait lighting",
    "warm golden hour sunlight",
    "cinematic rim lighting",
    "soft diffused daylight"
]

BACKGROUNDS = [
    "simple neutral studio background",
    "blurred interior room",
    "city bokeh background",
    "blurred outdoor park background",
    "clean textured wall background"
]


def generate_prompt_grid(target_count=300, seed=42):
    """
    Generates target_count (~300) diverse portrait prompts using stratified sampling.
    """
    rng = random.Random(seed)
    
    # Generate all combinations of (age, gender, ethnicity, expression)
    # 6 * 3 * 7 * 6 = 756 combinations
    combos = list(itertools.product(AGES, GENDERS, ETHNICITIES, EXPRESSIONS))
    rng.shuffle(combos)
    
    prompts = []
    for i in range(target_count):
        age, gender, ethn, expr = combos[i % len(combos)]
        light = LIGHTINGS[i % len(LIGHTINGS)]
        bg = BACKGROUNDS[i % len(BACKGROUNDS)]
        
        prompt = f"A high quality close-up portrait of {age} {ethn} {gender} with a {expr}, {light}, {bg}, realistic face, photography"
        prompts.append(prompt)
        
    return prompts


def get_f2_metadata(total=1500, base_seed=1000):
    """
    Returns list of dicts for F2 (SD-Turbo):
    1,500 images, seed 1000 + index, cycling through the 300 prompts.
    """
    grid = generate_prompt_grid(300, seed=42)
    meta = []
    for idx in range(total):
        prompt = grid[idx % len(grid)]
        seed = base_seed + idx
        meta.append({
            "model": "sd_turbo",
            "generator": "F2",
            "image_idx": idx,
            "seed": seed,
            "prompt": prompt,
            "filename": f"f2_sdturbo_{idx:05d}.png"
        })
    return meta


def get_f3_metadata(total=1500, base_seed=3000):
    """
    Returns list of dicts for F3 (SD1.5, HELD OUT):
    1,500 images, other seeds (3000 + index), same prompt grid.
    """
    grid = generate_prompt_grid(300, seed=42)
    meta = []
    for idx in range(total):
        prompt = grid[idx % len(grid)]
        seed = base_seed + idx
        meta.append({
            "model": "sd_v1_5",
            "generator": "F3",
            "image_idx": idx,
            "seed": seed,
            "prompt": prompt,
            "filename": f"f3_sd15_{idx:05d}.png"
        })
    return meta


if __name__ == "__main__":
    grid = generate_prompt_grid(300)
    print(f"Generated {len(grid)} prompts in grid.")
    print("Sample prompt 0:", grid[0])
    print("Sample prompt 1:", grid[1])
    print("Sample prompt 299:", grid[299])
    f2_meta = get_f2_metadata(1500)
    f3_meta = get_f3_metadata(1500)
    print(f"F2 metadata: {len(f2_meta)} rows, seeds {f2_meta[0]['seed']} to {f2_meta[-1]['seed']}")
    print(f"F3 metadata: {len(f3_meta)} rows, seeds {f3_meta[0]['seed']} to {f3_meta[-1]['seed']}")
