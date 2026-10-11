# Neuro Circuits hackathon deck

Source of the ten-slide presentation published as a Slides artifact: https://claude.ai/artifact/FiDdD9BxFAjGrDE7Ny3biM

- `project/deck.json`: slide order and sections; `project/slides/<id>.html`: one slide per file (1920x1080, inline styles,
  black on white only). Images are referenced as `/_blob/<id>` uploads; `assets/` holds the originals.
- `assets/*_stats.json`: the numbers on the example slides, extracted from each run's `events.jsonl`
  (tone = 01M4KKBWGDCY4NZ6VWZWXR8PE5, tone2 = 01M4NXX5B28WJ1264WVC57DF59, wave = 01M4P3X7N9P2CA8HKEBAVSS4X0,
  blink = 01M4KC3VRRBJ351GQ2CF8FBCSP, reg = 01M4KD1YRG3TJZ9FW91WHCAJKH, fan = 01M4KHABSF7PP39B3E6EXSMZPB).
- Schematics are the reports' `final_schematic.svg` rendered onto white; plots are re-simulated from each final netlist.
