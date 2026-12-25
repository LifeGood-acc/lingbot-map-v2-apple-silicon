# LingBot-Map V2 für Apple Silicon (inoffiziell)

[English](README.md) · Deutsch

<img src="assets/icon.svg" width="96" height="96" alt="Symbol: ein Chip mit grünem Kameraweg und drei gelben Punkten">

Dieses Paket lässt das Basismodell von
**[LingBot-Map 2.0 (lingbot-map-v2)](https://github.com/Robbyant/lingbot-map-v2)** des Robbyant-Teams auf dem Grafikchip von Macs mit Apple-Chip
laufen (PyTorch MPS). Das Original braucht eine Nvidia-Karte mit CUDA und FlashInfer. Hinein kommt ein Ordner mit
Videobildern, heraus kommen je Bild eine Kameraposition, ein Satz Linsendaten und eine Tiefenkarte.

> **Originalprojekt:** [Robbyant/lingbot-map-v2](https://github.com/Robbyant/lingbot-map-v2) ·
> [Arbeit](https://arxiv.org/abs/2611.36099) · [Gewichte](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming)
>
> **Inoffiziell.** Nicht von den Autoren von LingBot-Map 2.0, von Robbyant oder Meta erstellt, unterstützt oder empfohlen.
> **Nur für nichtkommerzielle Zwecke.** Siehe [Lizenz](#lizenz).

![Eine Autofahrt durch einen Ort von oben: Ein weißer Kameraweg führt durch 3D-Punkte von Straßen und Häusern](docs/images/de/cover.png)

*Echtes Ergebnis dieser Anpassung: Kameraweg und 3D-Punkte der KITTI-Folge 07, nur aus den Videobildern berechnet. Die Farbe
zeigt die Höhe.*

[So funktioniert es](#so-funktioniert-es) · [Installation](#installation) · [Benutzung](#benutzung) · [Messwerte](#messwerte) ·
[Grenzen](#grenzen) · [Tests](#tests) · [Lizenz](#lizenz)

## So funktioniert es

![Videobilder laufen auf dem Grafikchip des Macs durch das Originalnetz und die Teile dieses Repositorys und werden zu Kamerapositionen, Linsendaten und Tiefenkarten](docs/images/de/workflow.svg)

Das Netz und seine Gewichte bleiben die des Originals. Dieses Repository ersetzt nur, was CUDA braucht: den Ablauf Bild für
Bild und den Speicher für frühere Bilder. Alle Änderungen stehen in [CHANGES.md](CHANGES.md) (englisch).

## Installation

Python ab 3.10 auf einem Mac mit Apple-Chip. **Diese Schritte sind noch nicht auf einem frischen System getestet.** Der Code
selbst lief aus Arbeitskopien dieses Repositorys und des Originals. Wenn ein Schritt nicht klappt, öffne bitte ein Issue.

```bash
python -m venv .venv && source .venv/bin/activate
pip install .
pip install --no-deps "git+https://github.com/Robbyant/lingbot-map-v2@27cf2bde062058c0dda854016b9b57322b8237d8"
```

`--no-deps` ist wichtig: Das Originalpaket verlangt FlashInfer. Das braucht CUDA und wird hier ersetzt.

Die Gewichte (4,6 GB) liegen nicht in diesem Repository. Der erste Start lädt sie von der Seite der Autoren,
[robbyant/lingbot-map-v2-base-streaming](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming), in einer festen
Version und prüft ihre SHA-256-Summe. Für eine eigene Kopie gib mit `--weights` einen Ordner an, der `model.safetensors`,
`config.json` und `SHA256SUMS` enthält.

## Benutzung

```bash
lingbot-map2-mps --images pfad/zu/bildern --output ergebnis.npz
```

Nötig sind mindestens 8 PNG- oder JPEG-Bilder in natürlicher Reihenfolge der Dateinamen. Sie werden verkleinert und mittig
auf 512 x 288 zugeschnitten. Eine andere Größe wählst du mit `--width` und `--height` (Vielfache von 16).

```python
from pathlib import Path
from lingbot_map2_mps import StreamingModel

model = StreamingModel.from_pretrained()          # oder from_pretrained("pfad/zu/gewichten", dtype="fp16")
result = model.run(sorted(Path("bilder").glob("*.png")))
```

| Schlüssel | Form | Bedeutung |
|---|---|---|
| `poses_c2w` | N, 4, 4 | Kamera zu Welt; x rechts, y unten, z nach vorn |
| `intrinsics` | N, 3, 3 | in Pixeln des verkleinerten Bildes |
| `depth` | N, H, W | gleicher unbekannter Maßstab wie die Kamerapositionen, keine Meter |
| `depth_conf` | N, H, W | Vertrauen, mindestens 1 |
| `keyframes` | K | Bilder, die im Speicher bleiben |
| `names` | N | Dateinamen (nur auf der Kommandozeile) |

`StreamingModel.stream(frames, persistent)` liefert die Ergebnisse Bild für Bild.

## Messwerte

Ein MacBook Pro mit Apple M1 Max, PyTorch 2.15.0, andere Programme liefen nebenher. KITTI-Odometrie, `image_2`, 512 x 288,
Bahnfehler nach Sim(3)-Ausrichtung (quadratisches Mittel), berechnet wie im Benchmark des Originals:

| Folge | Genauigkeit | Bilder | Schlüsselbilder | Bahnfehler | Zeit je Bild |
|---|---|---|---|---|---|
| 04 | bf16 | 271 | 271 | 0,42 m | 1,4 s |
| 04 | fp16 | 271 | 271 | 0,40 m | 1,0 s |
| 04 | fp32 | 271 | 271 | 0,40 m | 6,6 s |
| 07 | bf16 | 1101 | 282 | 2,09 m | 1,5 s |

In fp32 stimmen Grafikchip und Prozessor an den ersten 40 Bildern der Folge 04 überein: mittlerer Unterschied der Tiefe
0,0001 %, der Kamerabahn 0,0004 % der Strecke.

<img src="docs/images/de/path.svg" width="640" alt="KITTI-Folge 07 von oben: der berechnete Kameraweg liegt nah am gemessenen">

![Drei Tiefenkarten einer Straße mit parkenden Autos und Bäumen, Nahes gelb, Fernes dunkelblau](docs/images/de/depth.png)

*Tiefenkarten derselben Fahrt.*

Die Arbeit der Autoren nennt 1,09 m (Folge 04) und 3,92 m (Folge 07) für *Ours (Online)*. Das ist **nicht dasselbe Modell**:
Laut den [Hinweisen der Autoren](https://github.com/Robbyant/lingbot-map-v2/blob/27cf2bde062058c0dda854016b9b57322b8237d8/benchmark/README.md)
wurden die veröffentlichten Gewichte nur vorwärts trainiert, die Arbeit nutzt dagegen ein gemeinsam trainiertes Modell. Werte
je Folge für die veröffentlichten Gewichte haben wir nicht gefunden. Unsere Zahlen bestätigen oder schlagen die Arbeit also
nicht. Einen Vergleich mit dem Original auf einer Nvidia-Karte haben wir nicht gemacht.

## Grenzen

- Nur das Basismodell. Die Variante mit nachträglicher Korrektur (Geometric Context Reconsolidation) aus der Arbeit fehlt in
  der Veröffentlichung des Originals und deshalb auch hier.
- Höchstens 1024 Schlüsselbilder je Durchlauf. Wie im Original wird jedes `ceil(N/320)`-te Bild zum Schlüsselbild.
- Kein `torch.compile`, kein Auslagern in den Hauptspeicher, kein Betrachter.
- Auf langen Wegen driftet die Kameraposition, und bei Glas, Wasser, Himmel und bewegten Dingen kann die Tiefe falsch sein.
  Nutze die Ergebnisse nicht, wo Sicherheit davon abhängt.

## Tests

Die Tests brauchen keine Gewichte.

```bash
python -m unittest discover -s tests -v              # Bildspeicher, wenige Sekunden
RUN_SLOW=1 python -m unittest discover -s tests -v   # zusätzlich das ganze Netz gegen den Originalcode, etwa 10 GB
```

## Lizenz

Diese Anpassung steht wie das Original unter [CC BY-NC 4.0](LICENSE): Copyright 2026 The Robbyant Team Authors, Änderungen
Copyright 2026 LifeGood. Alle Änderungen stehen in [CHANGES.md](CHANGES.md). Ohne jede Gewähr. Maßgeblich sind die englischen
Lizenztexte.

Das Originalpaket und die Gewichte enthalten Teile unter der DINOv3 License und der FAIR Noncommercial Research License. Diese
erlauben nur nichtkommerzielle Forschung, Entwicklung und Lehre und schließen zum Beispiel militärische Nutzung aus. Mit der
Installation nimmst du diese Bedingungen an. Die Texte liegen unter [LICENSES](LICENSES/THIRD_PARTY.md).

Die Bilder `cover`, `path` und `depth` in `docs/images` sind aus den
[KITTI-Odometriedaten](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) von Geiger, Lenz und Urtasun berechnet und
stehen deshalb unter [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Originalfotos aus KITTI enthalten
sie nicht.

## Dank

Modell, Gewichte und Originalcode: The Robbyant Team, [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2). Bitte
zitiere ihre Arbeit und nicht diese Anpassung. Wenn du Ergebnisse veröffentlichst, nenne auch DINOv3 von Meta, so verlangt es
dessen Lizenz.

```bibtex
@misc{chen2026reconsolidatablestreaming3dreconstruction,
      title={Reconsolidatable Streaming 3D Reconstruction},
      author={Yihang Chen and Lin-Zhuo Chen and Jian Gao and Jiacheng Dong and Yao Yao and Nan Xue and Xing Zhu and Yujun Shen and Yinghao Xu},
      year={2026},
      eprint={2611.36099},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.36099},
}
```
