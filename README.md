# Calibrated AI Triage Cuts the Cost of Visual Inspection

Code and results of my paper for one of my courses. It uses the template of the MM Science Journal but is neither published nor peer-reviewed

**[Paper](paper/calibrated-ai-triage.pdf) · [Slides](slides/calibrated-ai-triage-slides.pdf) · [Slides with animations](slides/calibrated-ai-triage-slides.pptx)**

![Inspection station with three actions: accept, refer to inspector, reject](results/figures/fig1_station.png)

## Abstract

Deep-learning classifiers still make errors on production images. We model an inspection station that uses each part’s calibrated defect probability to accept, reject or refer it to an inspector (triage). Costs and the inspector’s error rates set its two thresholds. On a casting benchmark, no part was referred. On KolektorSDD2 production images at an assumed 3% defect share, triage referred 1.9% of parts. Under assumed costs and an inspector model, it cost 75.6% (95% CI: 59.5 to 88.4%) less than 100% manual inspection. Its saving over the AI alone, 12.4% (95% CI: −5.9 to 37.7%), rests on two defective test images. Inspecting rather than rejecting referred parts saved only 3.4% (95% CI: −7.5 to 17.1%). The AI looked calibrated overall but understated the risk among accepted parts 7.2-fold (binomial 95% CI: 3.1 to 14.3). Mostly for this reason, triage cost 4.2 times its predicted cost (95% CI: 1.3 to 329).

## Usage

```bash
pip install uv
uv sync                  # Python 3.13 and uv.lock
uv run triage analyze    # result tables
uv run triage figures    # figures
uv run pytest            # checks against the numbers in the paper
```

The stored network outputs in `results/predictions/` are enough, neither the data sets nor a GPU are needed

## License

The paper is licensed under CC BY 4.0. The data sets, [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) (CC BY-NC-SA 4.0) and [casting product images](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) (CC BY-NC-ND 4.0), are not included
