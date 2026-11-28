# ⛽ FuelTruth: is it the petrol, my vehicle, or normal?

**ML Lab project (CS604PC) · B.Tech CSE III-II · BH23**

## The project in simple words

Since 2026, the normal petrol at every bunk is **E20** (20% ethanol). Many riders say their
mileage has dropped a lot. But a drop can happen for 3 different reasons:

| Reason | Example |
|---|---|
| **Normal**, E20 itself | E20 really does give a few % less mileage. Nothing is wrong. |
| **The vehicle** | Service overdue, low tyre air |
| **The petrol bunk** | Bad or short-filled petrol at one particular bunk |

A normal person can't tell which one it is. **FuelTruth tells them.**

### What the user does
1. Opens the website and picks their vehicle (e.g. Honda Activa, 2019).
2. Enters **km on the trip meter** and **litres filled**.
3. Answers 4 quick questions (city or highway? pillion? last service? tyre air checked?).
4. Presses **Check my mileage**.

### What the user sees
* "Your Activa gave **30 km/l**. A healthy one should give **36 km/l**."
* A verdict: ✅ normal, 🔧 *probably your vehicle*, or ⚠️ *probably the petrol from this bunk*,
  with the reason and what to do.
* How much money the drop cost on this tank.
* A map of petrol bunks: 🟢 normal / 🔴 many riders got low mileage here.

### The idea behind it (one example)
Ravi's Activa gives 30 km/l at Uppal Fuel Station.
1. The app knows a healthy 6-year-old Activa in city traffic on E20 gives about **36**,
   so Ravi is **17% low**. That's too much to be just E20.
2. The app checks other riders who filled at the **same bunk**: they were *also* about 17% low.
   → it's probably **the petrol**.
3. If the other riders at that bunk got normal mileage, the problem only follows Ravi's
   vehicle → it's probably **his vehicle**.

That's the whole project. ML is used to learn "what mileage *should* be", to decide
"is this drop abnormal?", to find "bunk or vehicle?", and to rate bunks.

## Where the ML is used (for your lab record and viva, not shown on the website)

The website only shows plain results. The 10 lab programs are separate files you run in the
terminal. Each one is a real part of the system:

| # | Lab experiment | What it does in FuelTruth | Shown to the user as |
|---|---|---|---|
| 1 | Mean, median, mode, variance, SD | Summarises a vehicle's mileage, consistency per bunk | — |
| 2 | Array ops (NumPy/SciPy/math) | km ÷ litres = mileage, cost, service reminder (%), odd fills (z-score) | "Your mileage" |
| 3 | Pandas + Matplotlib | Explores and charts the data | — |
| 4 | FIND-S | Learns the pattern of a "bad fill" | — |
| 5 | Linear regression (simple + multiple) | Learns what mileage a vehicle **should** give | "A healthy … should give" and "E20 lowers mileage by …%" |
| 6 | Decision tree | Low mileage → **bunk or vehicle?** | The ⚠️ / 🔧 verdict |
| 7 | KNN | Finds riders with similar vehicles | "Riders with similar vehicles average …" |
| 8 | Logistic regression | Probability that a fill is **abnormally** low | Decides normal vs. not normal |
| 9 | K-Means | Groups bunks by riders' results | 🟢 / 🔴 bunk map |
| 10 | MLP neural network (Keras) | Second model for expected mileage, compared with Exp 5 | — (Exp 5 was more accurate, so the site uses Exp 5) |

How a check flows:
```
km & litres ─► mileage (Exp 2)
vehicle + conditions ─► expected mileage (Exp 5) ─► "% lower than it should be"
                                                     │
              is it abnormal? (Exp 8 logistic) ◄─────┘
                     │ yes
              bunk or vehicle? (Exp 6 tree)   ◄── other riders at this bunk (Exp 9 K-Means ratings)
```

## How to run (Ubuntu)

```bash
cd fueltruth
python3 -m venv venv          # once
source venv/bin/activate      # every new terminal
pip install -r requirements.txt   # once

python train_all.py           # runs all 10 lab programs + trains the models
streamlit run app.py          # the website → http://localhost:8501
```

**In the lab**, run any single experiment:
```bash
python lab/exp01_stats.py
python lab/exp06_decision_tree.py
python lab/exp09_kmeans.py
...
```
Each prints its output, and charts are saved in `outputs/`.

## Data

* `data/fill_logs.csv`: 3,539 **sample (simulated)** fills from 160 riders, 12 common vehicles,
  66 petrol bunks in 6 cities (Hyderabad, Bengaluru, Chennai, Mumbai, Delhi, Pune). The bunk names
  are **made up**. 8 bunks were secretly made "bad" in the simulation, and K-Means finds all 8,
  which shows the method works.
* **Works for any city in India.** Riders pick their city (or type any town) and can add a bunk
  that isn't listed. `places.py` finds it on the map using OpenStreetMap; if the location can't be
  found, the bunk still works, it just has no map pin.
* **Making it real:** create a Google Form with the same questions and ask friends and family
  to log every full-tank fill for a month. Add the rows to `fill_logs.csv`, then run
  `python train_all.py`. The website's "Share this result" button also adds rows.

## Things to say honestly in the viva
* The sample data is simulated, which is why the accuracy is so high. Real data will be noisier.
* A 🔴 bunk is "worth checking", not proof. Only a lab test can prove fuel is bad.
* The site rejects impossible numbers (e.g. 40 km/l for an Alto) instead of guessing.
* The simple linear regression beat the neural network on this small dataset.