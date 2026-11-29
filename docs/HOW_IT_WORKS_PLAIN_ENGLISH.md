# How SignBridge Works (Plain-English Guide)

If you are not a programmer or AI engineer, this guide explains every piece of SignBridge in everyday language — why each file exists, what happens from the moment you raise your hands to the moment your laptop speaks, and how the custom sign trainer learns new words in 5 seconds.

---

## 1. The Big Idea in One Picture

Normal video AI tries to look at raw camera pixels (which breaks when lighting changes, your shirt color changes, or someone walks behind you). SignBridge does something much smarter:

1. **Trace invisible "connect-the-dots" joints on your hands and body** right inside your browser (MediaPipe).
2. **Measure the shape and movement of those dots relative to your own shoulders and wrists** (so sitting closer, farther, left, or right doesn't confuse the AI).
3. **Send those numbers into three trained "word-guessing brains" + your personal custom sign list**.
4. **Filter out pauses and resting hands** so the screen doesn't spam `"GOOD GOOD GOOD"` every split-second.
5. **Turn sign-order words into natural spoken English**, read them aloud on your laptop speaker, and **listen through your laptop microphone** to caption what the other person says back.

---

## 2. Step-by-Step: What Happens When You Sign

### Step A — Connecting the Dots (MediaPipe Holistic)
Think of MediaPipe like a fast digital sketch artist watching your webcam. Instead of saving video, it immediately turns each camera frame into coordinates for:
- **21 dots on your left hand** (wrist, knuckles, finger joints, fingertips)
- **21 dots on your right hand**
- **Upper-body anchor dots** (nose, left/right shoulders, elbows, wrists, hips)

All of this runs locally inside Chrome/Edge using a compact bundled file (`holistic_landmarker.task`). **No video is uploaded to any server.**

### Step B — Making Distances Camera-Proof (Normalization)
If you sit 1 foot closer to your laptop today than yesterday, your hand looks bigger on screen. Before any AI sees the dots:
- Each finger dot is measured relative to its **wrist**, divided by your **palm size**.
- Your wrist location is measured relative to the **center of your shoulders**, divided by your **shoulder width**.

That means whether you sit upright, lean slightly left, or move back in your chair, the mathematical shape of a sign stays nearly identical.

### Step C — Three AI Brains Working Together (ONNX Runtime)
Usually AI models are trained using Python (`PyTorch`), which normally requires heavy cloud servers. We converted (`exported`) all trained neural networks into **.onnx** format — think of `.onnx` like turning a chef's recipe book into a pocket laminated card that Chrome and Edge can execute directly on your laptop CPU/GPU in milliseconds:

1. **`signbridge_core.onnx` (Our Custom-Trained ISL Brain):**
   Trained by us directly on `254` real recordings extracted from the open `bridgeconn/sign-dictionary-isl` dataset across `37` everyday words (`help`, `good`, `want`, `sick`, `family`, `friend`, `eat`, `drink`, `name`, `sorry`, etc.). Because we trained it using our camera-proof features, it handles everyday laptop camera angles cleanly.
2. **`isl_include263.onnx` (Broad 263-Word ISL Dictionary):**
   A peer-reviewed Indian Sign Language Transformer built by IIT Madras / AI4Bharat covering `263` signs across places, days, colors, family, and daily life.
3. **`asl_77.onnx` (American Sign Language + Fingerspelling A–Z):**
   Recognizes `26` ASL fingerspelling letters (`A–Z`) plus `51` common ASL signs (`hello`, `thank you`, `help`, `please`, `water`, `yes`, `no`, etc.).

### Step D — Stop Word-Spam (`MotionStabilityGate`)
If an AI predicts `"help"` 30 times per second while you hold your hand up, a naive app would type `"help help help help help"`. SignBridge uses a smart 3-stage gate:
1. **IDLE (Resting):** When your hands aren't moving much or aren't raised, nothing is added.
2. **SIGNING (Active Movement):** As soon as you start signing, the app collects a smooth motion window and checks predictions.
3. **COOLDOWN (Locked In):** Once the AI agrees across multiple consecutive frames (`Hold Frames`, default 3), it drops **one clean word chip** into `"Your Sentence"`, then waits briefly (`1.1 seconds`) before listening for the next sign.

### Step E — 5-Second Custom Sign Trainer (Why It Needs No Cloud)
What if you want a sign for **"Chai"**, **"Inhaler"**, or a family member's name? You don't have 500 training videos to train a giant neural network — and you shouldn't have to wait hours.

Inside **Custom Signs**, you record just **3 quick 1.35-second takes**. SignBridge averages the 3D dot movements and compares future gestures using **Dynamic Time Warping (DTW)** — an algorithm that stretches or compresses timing so signing slightly faster or slower still matches!
- It even warns you if your new sign looks accidentally too similar to an existing saved sign.
- You can save/share custom sign packs as `.signpack.json` files.
- There is also a 1-click **"Load 16 Real ISL Starter Signs"** button (`Water`, `Food`, `Mother`, `Brother`, `Please`, `Thank`, `Yes`, `Wait`, `Stop`, etc.).

### Step F — Cleaning Grammar & Talking Both Ways
Sign languages don't follow English word order (for example, ISL often signs time first and verb last: `"TOMORROW I MARKET GO"`, or `"I WATER WANT"`, or `"YOUR NAME WHAT"`).
- SignBridge's offline **Grammar Engine** rearranges those patterns into natural English (`"Tomorrow, I go to market."`, `"I want water."`, `"What is your name?"`), restores missing `"am / is / are"`, joins fingerspelled letters (`I N D I A` → `INDIA`), and reads it out through your laptop speakers when you press **`Space`** (or click **Speak Sentence**).
- If you want, you can optionally paste a Google Gemini API key in **Settings** for AI-polished phrasing when online — or leave it blank so everything works offline.
- When the other person wants to reply, press **`M`** (**Listen to Reply**) so their voice appears as big readable text on screen, **or** let them type directly in the reply box, **or** press **`F`** (**Flip Screen**) to turn the whole laptop screen into a huge high-contrast billboard.

---

## 3. Plain-English Glossary

| Term | What It Really Means |
|---|---|
| **MediaPipe Holistic** | Google's camera tracker that turns video of your hands and upper body into invisible numbered coordinate points (landmarks). |
| **PyTorch** | The Python laboratory tool used to train `SignBridgeNet` on real sign recordings before packing it for the browser. |
| **ONNX (`.onnx`)** | A universal portable format for AI models so they run right inside Chrome/Edge without needing Python installed. |
| **WASM (WebAssembly)** | High-speed miniature engine bundled with the website so heavy AI math runs fast inside your browser tab safely. |
| **DTW (Dynamic Time Warping)** | Smart pattern matcher that compares two gestures even if one was signed slightly slower or faster than the other. |
| **Gloss** | The raw individual word label recognized from one sign (e.g. `WATER`), before grammar turns it into a full English sentence. |
