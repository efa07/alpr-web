# Ethiopian plate identity and formats

`anpr/plate_formats.json` separates serial ranking hints (`serial_shapes`) from verified full-plate definitions (`formats`). Each L represents a Latin letter and D a digit. The five-digit and letter-plus-five-digit shapes reflect local camera examples. The three-letter shapes follow the character counts in [Ethiopian Ministry of Transport and Logistics Directive 1050/2025, Article 5](https://motl.gov.et/sites/default/files/resource/5050_Vehicles%20Plates%20Directive.pdf#page=7). These are soft preferences among observed serial candidates. They neither rewrite characters nor disqualify other layouts.

No complete plate format is enabled. The camera images include different plate generations and the archive does not supply a reliable mapping for regional Ethiopic identifiers.

Unknown format validity, region, category and registration fields remain null. A neural OCR string is not automatically a complete plate identity. Latin FastPlateOCR outputs are retained separately from optional raw Tesseract Amharic output. No missing region/category is inferred from the pretrained model's country head.

An enabled JSON format must contain `id`, `verified: true`, `source`, `region`, `category`, `layout`, `positions`, `pattern`, `required_fields`, and `optional_fields`. Each `positions` entry is the allowed character string for that exact observed position. Its list length defines both minimum and maximum length; add another separately reviewed definition for each verified length/layout. `pattern` is a full-match regular expression with named groups such as `registration_number`, `region_code`, `category_code`, `ethiopic_text`. Required fields must have named groups. Keep region/category metadata null where unsupported. Configuration is trusted administrator input, not an API input.

Review against official documentation and representative labeled images before adding a definition. Unit tests use an explicitly synthetic `A` plus three digits constraint; it is not shipped as an Ethiopian format. Multiple matching definitions remain unknown.

Correction proposes alternatives only where a verified position excludes the observed character, an unambiguous allowed confusion alternative exists, and the original per-character score is below 0.85. Raw text, original score, changed positions and source are retained. High-confidence substitutions, global O→0 replacement, forced nearest-format matching and unsupported region guesses are prohibited.

The supplied Roboflow export declares CC BY 4.0, workspace `alpnr`, project `ethiopian-plate-nuber`, version 3. Attribution: https://universe.roboflow.com/alpnr/ethiopian-plate-nuber/dataset/3 . Imported annotation metadata remains in `dataset/statistics.json`; no images were uploaded externally.
