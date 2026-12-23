# Ethiopian plate identity and formats

`anpr/plate_formats.json` intentionally contains no enabled format definitions. The repository and supplied archive do not establish authoritative countrywide rules. The archive contains character boxes, category-code classes and a generic `-` class, not a reliable complete mapping of regional Ethiopic identifiers. The internet search did not establish an authoritative specification suitable for encoding all requested regions/categories.

Unknown format validity, region, category and registration fields remain null. A neural OCR string is not automatically a complete plate identity. Latin FastPlateOCR outputs are retained separately from optional raw Tesseract Amharic output. No missing region/category is inferred from the pretrained model's country head.

An enabled JSON format must contain `id`, `verified: true`, `source`, `region`, `category`, `layout`, `positions`, `pattern`, `required_fields`, and `optional_fields`. Each `positions` entry is the allowed character string for that exact observed position. Its list length defines both minimum and maximum length; add another separately reviewed definition for each verified length/layout. `pattern` is a full-match regular expression with named groups such as `registration_number`, `region_code`, `category_code`, `ethiopic_text`. Required fields must have named groups. Keep region/category metadata null where unsupported. Configuration is trusted administrator input, not an API input.

Review against official documentation and representative labeled images before adding a definition. Unit tests use an explicitly synthetic `A` plus three digits constraint; it is not shipped as an Ethiopian format. Multiple matching definitions remain unknown.

Correction proposes alternatives only where a verified position excludes the observed character, an unambiguous allowed confusion alternative exists, and the original per-character score is below 0.85. Raw text, original score, changed positions and source are retained. High-confidence substitutions, global O→0 replacement, forced nearest-format matching and unsupported region guesses are prohibited.

The supplied Roboflow export declares CC BY 4.0, workspace `alpnr`, project `ethiopian-plate-nuber`, version 3. Attribution: https://universe.roboflow.com/alpnr/ethiopian-plate-nuber/dataset/3 . Imported annotation metadata remains in `dataset/statistics.json`; no images were uploaded externally.
