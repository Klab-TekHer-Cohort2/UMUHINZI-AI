# Advice review guide (Kinyarwanda + chemical verification)

This file is the checklist for a native Kinyarwanda speaker and a field
agronomist (for example RAB or a sector agronomist) to approve the advice in
`app/data/pests.json` and `app/i18n/rw.py` before production use.

Two rules matter most:

1. **No chemical detail is spoken or written until a reviewer verifies it.**
   Every `chemical_options` entry starts with `dose`, `waiting_days_before_harvest`,
   `verified_by` and `verified_on` set to `null`. While those stay empty, the
   app only says: "Ask your sector agronomist or a licensed agro-dealer for an
   approved product." It never names a dose, a product brand or a waiting
   period from memory.
2. **Home methods are labelled as low-proof.** The exact recipes (soap, ash,
   neem, handpicking) are included because farmers already use them, but the
   app adds "Home methods have limited proof." Do not remove that sentence.

## What to review

- [ ] Kinyarwanda wording for every key in `rw.ADVICE_TEXT` (all entries have
      an `en` reference translation next to them).
- [ ] Which chemical active ingredients are actually registered and available
      in Rwanda for each pest.
- [ ] The label dose and pre-harvest waiting days for every approved product.
- [ ] That the listed `sources` still support the symptoms, timing and steps.

## How to approve a chemical option

In `app/data/pests.json`, fill the four empty fields for an option you have
confirmed:

```json
{
  "active_ingredient": "emamectin benzoate",
  "example_use": "...",
  "dose": "e.g. 200 ml per 20 L knapsack, label rate",
  "waiting_days_before_harvest": 7,
  "verified_by": "Name, RAB agronomist",
  "verified_on": "2026-12-02"
}
```

Only options with **all** of `dose`, `waiting_days_before_harvest` and
`verified_by` filled are surfaced by `diagnosis.chemical_guidance()`. Partial
entries are ignored on purpose.

## Chemical options awaiting verification

All rows below are currently **unverified**. Add the dose, waiting days,
reviewer name and date after checking the product label and current Rwanda
registration.

| Pest | Active ingredient | Example use | Dose | Waiting days | Verified by | Verified on |
| --- | --- | --- | --- | --- | --- | --- |
| Fall armyworm | emamectin benzoate | Whorl-directed spray, small larvae (FAO integrated FAW list) | _pending_ | _pending_ | | |
| Fall armyworm | chlorantraniliprole | Whorl-directed spray, small larvae (FAO integrated FAW list) | _pending_ | _pending_ | | |
| Fall armyworm | indoxacarb | Foliar spray, larvae (FAO integrated FAW list) | _pending_ | _pending_ | | |
| Maize stalk borer | cypermethrin | Whorl or stem-directed spray, early larvae (Plantwise) | _pending_ | _pending_ | | |
| Maize stalk borer | deltamethrin | Whorl or stem-directed spray, early larvae (Plantwise) | _pending_ | _pending_ | | |
| Bean fly | dimethoate | Seed or foliar treatment (Plantwise) | _pending_ | _pending_ | | |
| Potato late blight | metalaxyl | Protective fungicide spray (Plantwise / RAB) | _pending_ | _pending_ | | |
| Potato late blight | mancozeb | Protective fungicide spray (Plantwise / RAB) | _pending_ | _pending_ | | |

Cassava mosaic disease and banana bacterial wilt have no chemical options
because the cited sources do not list a curative spray; the app only advises
certified planting material and field hygiene.

## Sources used per pest

### Fall armyworm
- FAO Farmer Field School guide: https://openknowledge.fao.org/server/api/core/bitstreams/64c9d3bd-c706-427d-b6ac-be965fb02cf1/content
- FAO/CABI pocket guide: https://www.cabi.org/wp-content/uploads/FAW-pocket-guide.pdf
- FAO integrated FAW management (active ingredients): https://openknowledge.fao.org/server/api/core/bitstreams/b05c8901-0886-42db-8f4f-df2bdf761047/content

### Maize stalk borer
- Plantwise Rwanda factsheet: https://plantwiseplusknowledgebank.org/doi/10.1079/pwkb.20147800314
- CABI datasheet: https://www.cabidigitallibrary.org/doi/pdf/10.5555/20203075710
- Plantwise Tanzania factsheet: https://plantwiseplusknowledgebank.org/doi/full/10.1079/pwkb.20137804340

### Cassava mosaic disease
- Plantwise Rwanda factsheet: https://plantwiseplusknowledgebank.org/doi/pdf/10.1079/pwkb.20127801773?download=true
- CABI datasheet: https://www.cabidigitallibrary.org/doi/pdf/10.5555/20203114203

### Bean fly
- Plantwise Ghana factsheet: https://plantwiseplusknowledgebank.org/doi/full/10.1079/pwkb.20177801288
- CABI datasheet: https://www.cabidigitallibrary.org/doi/10.1079/cabicompendium.33002

### Banana bacterial wilt
- FAO newsroom: https://www.fao.org/newsroom/detail/Battling-a-banana-killer-in-East-Africa/en
- FAO banana diseases: https://www.fao.org/fileadmin/templates/agphome/documents/Pests_Pesticides/caribbeantr4/02BananaDiseases.pdf

### Potato late blight
- Plantwise Rwanda factsheet: https://factsheetadmin.plantwise.org/Uploads/PDFs/20127801767.pdf
- CABI Rwanda factsheet: https://plantwiseplusknowledgebank.org/doi/full/10.1079/pwkb.20147800318

## Sign-off

- Kinyarwanda reviewer: ______________________  Date: __________
- Agronomist (chemical doses): _______________  Date: __________
