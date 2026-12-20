# How `T4` and `T5` Figure Out Direction and Space

Every neuron before `T4` and `T5` (`R1–R6`, `L1–L5`, `Mi`, `Tm`) only knows *"this spot got brighter or darker right now."* None of them actually know **which way** an object is moving.

That changes with **`T4`** and **`T5`** — the very first **direction-selective motion detectors** in the *Drosophila* brain:
- **`T4`** detects moving **bright edges (ON motion)**, with its inputs sitting in the deepest layer of the **medulla (`M10`)**.
- **`T5`** detects moving **dark edges (OFF motion)**, with its inputs sitting in the first layer of the **lobula (`Lo1`)**.

Each of the ~750–800 optic columns has **4 subtypes** of `T4` and **4 subtypes** of `T5`, one for each cardinal direction:
- **`T4a` / `T5a`** → front-to-back
- **`T4b` / `T5b`** → back-to-front
- **`T4c` / `T5c`** → upward
- **`T4d` / `T5d`** → downward

Across the whole eye (~3,000 `T4` + ~3,000 `T5` neurons), they build a live **pixel-by-pixel map of local motion arrows**.

---

## The Space + Time Trick

How does a single neuron figure out direction? It combines **space** (reaching across **3 neighboring columns**) with **time** (mixing **fast** signals with **delayed** signals from the medulla).

Imagine one `T4` neuron whose job is to fire **only** when a bright edge moves **Left → Right**. It wires up to 3 neighboring columns like this:

```text
Pixel:       [ Left ]         [ Center ]        [ Right ]
Wire to T4:  SLOW (+)          FAST (+)          SLOW (-)
          (1 tick delay)      (instant!)     (1 tick delay, brake)
```

Now play both directions frame-by-frame:

### Case 1: Bright edge moves **Left → Right** *(preferred direction)*
- **Tick 0:** The edge hits **`[Left]`**, starting the `SLOW (+)` signal (it will arrive at `T4` on Tick 1).
- **Tick 1:** The edge reaches **`[Center]`**, triggering the `FAST (+)` signal immediately — at the **exact same moment** the delayed `SLOW (+)` signal from `[Left]` arrives.
- **Result:** `(+)` and `(+)` stack together → **BIG response!** `T4` fires.

### Case 2: Bright edge moves **Right → Left** *(opposite / "null" direction)*
- **Tick 0:** The edge hits **`[Right]`**, starting the `SLOW (-)` inhibitory brake (it will arrive at `T4` on Tick 1).
- **Tick 1:** The edge reaches **`[Center]`**, triggering `FAST (+)` — at the **exact same moment** the delayed `SLOW (-)` brake from `[Right]` lands on top of it.
- **Result:** `(+)` and `(-)` cancel each other out → **silence!**

### Why both a boost (`+`) and a brake (`−`) are needed
Without the delayed brake (`−`) on the opposite side, the Center `FAST (+)` wire would still fire on its own for wrong-way motion or whenever the whole screen flashes bright at once. Boosting the preferred direction **and** braking the opposite direction makes `T4` and `T5` razor-sharp about direction.

To detect the other 3 directions (back-to-front, upward, downward), the fly simply **rotates that exact same 3-wire layout**.

---

## Which Medulla Neurons Send Those 3 Signals?

| Wire Role | `T4` (ON — bright edges, in `M10`) | `T5` (OFF — dark edges, in `Lo1`) |
|---|---|---|
| **`SLOW (+)`** *(preferred-side boost)* | **`Mi9`** *(from slow `L3` — holds a tonic brake in the dark and releases it when light hits, acting like a slow boost)* | **`Tm9`** *(also from slow `L3`)* |
| **`FAST (+)`** *(center excitation)* | **`Mi1`** & **`Tm3`** *(from fast `L1`)* | **`Tm1`**, **`Tm2`**, & **`Tm4`** *(from fast `L2` / `L4`)* |
| **`SLOW (-)`** *(opposite-side brake)* | **`Mi4`** *(assisted by **`CT1`**)* | **`CT1`** *(compartmentalized inhibitory neuron reaching into `Lo1`)* |

---

## Where the Signals Go Next

Even though `T4` and `T5` collect their inputs in two separate layers (`M10` vs. `Lo1`), **both** send their outputs straight into the exact same **4 directional layers of the lobula plate (`LP1–LP4`)** (`T4a + T5a → LP1`, `T4b + T5b → LP2`, `T4c + T5c → LP3`, `T4d + T5d → LP4`), merging bright-edge and dark-edge motion back together by direction.
