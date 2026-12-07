# D03 - False Premise Detector

Module phat hien tien de sai (false premise) va xuat findings theo `contracts/run-bundle.schema.json`.

## Cach chay
- Chay detector: `python .\d03\detector.py .\contracts\examples\premise-demo.json -o .\d03\outputs\premise-detected.json`
- Kiem tra bundle: `python -m worker .\d03\outputs\premise-detected.json`
- Chay unit test: `python -m unittest discover -s .\d03 -v`
