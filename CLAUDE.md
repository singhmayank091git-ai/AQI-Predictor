# AQI Predictor MVP (Delhi): Project Rules for Claude Code

Read this whole file before writing any code. Follow it in every session.

## 1. Who I am and how to work with me

- I am a B.Tech first-year student with basic Python and JS. I am a beginner.
- This is an EVS (environmental science) college project. I must be able to explain every file in a viva.
- **After every step, explain in simple words what you did and why.** No jargon without a one-line explanation.
- Work in **small steps**. Do one thing, run it, show me the result, then wait for me to say continue.
- Do **not** add features that are not listed in this file. If you think something is useful, suggest it and wait.
- **Ask before** deleting files, renaming things, installing big libraries or changing the folder structure.
- Prefer simple, readable code over clever code. Add short comments explaining the "why".
- After each working step, remind me to run `git add . && git commit -m "<message>"`.

## 2. Project goal

Build a website that **predicts tomorrow's AQI for Delhi using a machine learning model we train ourselves**, shows the AQI category in colour, and gives health precautions using the **Indian National AQI (CPCB)**. We are NOT using the US AQI scale anywhere.

**Priority order:**
1. Predict future AQI (main goal, this is the AI part)
2. Show current AQI (calculated from live pollutant data)
3. Category, colour and precautions
4. Demo mode (pick a past date, compare predicted vs actual)
5. Chatbot (optional, only if I say time remains)

Timeline: 2 to 3 days. Keep everything minimal.

## 3. Tech stack (do not change without asking)

| Purpose | Tool |
|---|---|
| Training | Google Colab, pandas, numpy, scikit-learn |
| Charts | matplotlib (Colab), Plotly (app) |
| Save model | joblib |
| Web app | Streamlit, customised with injected CSS plus one animated HTML/CSS/JS block (`st.components.v1.html`). No separate frontend project. |
| Live data | Open-Meteo Air Quality API with the `requests` library (no API key) |
| Hosting | GitHub + Streamlit Community Cloud |
| Chatbot (optional) | Gemini API or Claude API, key stored in Streamlit secrets |

## 4. Architecture

### 4.1 Data flow

```
TRAINING (done once, in Colab)
Kaggle city_day.csv (CPCB data, Delhi rows)
   -> clean -> build features (src/features.py) -> time-based split
   -> train baseline + Linear Regression + Random Forest -> evaluate
   -> save best model: models/delhi_aqi_model.joblib

APP (runs every time a user opens the page)
Open-Meteo API (last ~7 days of hourly pollutants for Delhi)
   -> daily averages (src/data_fetch.py)
   -> daily AQI using CPCB breakpoints (src/aqi_calc.py)
   -> build the same features (src/features.py)
   -> load model, predict tomorrow's AQI (src/predict.py)
   -> category, colour, precautions (src/advice.py)
   -> display in Streamlit (app.py)

DEMO MODE (no live API needed)
Held-out test rows from the Kaggle data
   -> user picks a date -> model prediction vs actual AQI shown side by side
```

### 4.2 Folder structure

```
aqi-predictor/
├── CLAUDE.md                  (this file)
├── README.md
├── requirements.txt           (pin versions)
├── .gitignore                 (must include secrets and large raw data if needed)
├── .streamlit/
│   └── secrets.toml           (API keys, NEVER commit)
├── design/
│   └── reference/             (style reference screenshots, view before styling)
├── data/
│   ├── raw/city_day.csv       (Kaggle file)
│   └── processed/delhi_test.csv   (held-out test rows for demo mode)
├── notebooks/
│   └── 01_train_model.ipynb   (Colab notebook)
├── models/
│   └── delhi_aqi_model.joblib
├── src/
│   ├── breakpoints.py         (CPCB breakpoint table, see rule 5.1)
│   ├── aqi_calc.py            (pollutant values -> sub-indices -> AQI)
│   ├── data_fetch.py          (Open-Meteo calls)
│   ├── features.py            (ONE shared feature-building function)
│   ├── predict.py             (load model, predict)
│   ├── advice.py              (category, colour, precaution text)
│   ├── ui_styles.py           (global CSS, fonts, hides Streamlit chrome)
│   ├── hero_component.py      (animated hero as one HTML/CSS/JS block)
│   └── chatbot.py             (optional, later)
└── app.py                     (Streamlit entry point)
```

### 4.3 Key architecture rules

- **One feature function, used in both places.** `src/features.py` builds features. The Colab notebook and the app must use the exact same function and the same column order. A mismatch silently ruins predictions.
- Keep logic out of `app.py`. `app.py` only handles display. Calculations live in `src/`.
- Each file in `src/` has one job and short functions with docstrings.
- The model file is loaded once and cached with `@st.cache_resource`. API calls are cached with `@st.cache_data(ttl=3600)`.
- Delhi coordinates: latitude 28.6139, longitude 77.2090.

## 5. Data and model rules

### 5.1 AQI calculation (important)
- **Do NOT invent or recall CPCB breakpoints from memory.** I will provide the official CPCB breakpoint table (a teammate is verifying it). Put it in `src/breakpoints.py` exactly as I give it. If it is missing, stop and ask me.
- The overall AQI is the **maximum sub-index** across pollutants. The pollutant with the highest sub-index is the dominant pollutant. Follow the CPCB averaging method (which pollutants use which averaging period) as per the document I provide.
- Indian categories: Good (0-50), Satisfactory (51-100), Moderate (101-200), Poor (201-300), Very Poor (301-400), Severe (401 and above). Values above 500 are displayed as "500+".

### 5.2 Units
- The Kaggle data has CO in mg/m3. Open-Meteo gives pollutants in ug/m3. **Convert CO to mg/m3 before using it.** Check units for every pollutant before combining data. State the units in comments.

### 5.3 Training rules (in the Colab notebook)
- Use **Delhi rows only** from `city_day.csv`.
- Features: AQI of previous 1, 2, 3 days (lags), 7-day rolling mean of AQI, PM2.5, PM10, NO2, SO2, CO, O3, and month. Only use pollutants that the live API can also provide.
- Target: next day's AQI. Create it with `shift(-1)`. Create lags with `shift(+n)`. **Never let future information leak into the features.**
- Handle missing values with time interpolation, then drop rows that are still missing.
- **Split by time, not randomly.** Train on older years and test on the most recent period. Never use a random split.
- Always train a **baseline first** (tomorrow = today). Then Linear Regression, then Random Forest. Use `random_state=42`.
- Report MAE, RMSE, R2 and **category accuracy** (did we predict the right AQI category). Make a predicted-vs-actual line graph.
- The model must beat the baseline to be useful. If it does not, say so honestly. Do not hide it or tweak the numbers.
- 2020 had the COVID lockdown, which distorts AQI. Show me the effect and ask me whether to keep 2020 in training.
- Save the best model with `joblib.dump`. Save the test rows to `data/processed/delhi_test.csv` for demo mode.
- Day 2 and day 3 predictions are optional and only after the 1-day model works.

### 5.4 Live data rules
- Wrap every API call in `try/except` with a timeout (10 seconds). If it fails, the app must show a friendly message and offer demo mode. It must never crash.
- Note for the report: Open-Meteo air quality values are modelled estimates, not CPCB sensor readings, so they can differ from the training data. Do not hide this.

## 6. UI and design rules (Streamlit, "Option A": customised Streamlit)

The website must look **designed, not vibe-coded**, and must use **meaningful animation**. Reference screenshots are in `design/reference/`. **Look at them before styling anything.**

### 6.1 Design concept
- **Style reference:** a warm, editorial, mobile-first landing page (cream background, huge bold headlines, pill labels, white rounded cards, one clean accent). Use it as a **style reference only**. Do NOT copy its photos, logo, text or name. The result must be our own AQI design.
- **Core idea: the page shows how polluted the air is.** The warm cream background gets hazier and duller as AQI rises. The big AQI number, the scale bar and the haze all animate to the predicted value. Every animation must mean something about the data.
- Feel: calm, confident, clean, lots of white space. Not busy, not techy, not "dashboard".

### 6.2 Implementation approach (Streamlit only, no separate frontend)
- Global styling through **one CSS block** injected with `st.markdown(..., unsafe_allow_html=True)`, kept in `src/ui_styles.py`.
- Hide Streamlit's default header, main menu and footer so it does not look like a Streamlit app. Remove default padding where needed.
- The animated hero (headline with inline pill, count-up number, scale bar, haze particles) is **one self-contained HTML/CSS/JS block** rendered with `st.components.v1.html`, kept in `src/hero_component.py`. Python passes values (AQI, category, colour, PM2.5) into it. It must import its own fonts and CSS because it runs in an iframe.
- Style Streamlit tabs as pills, metric cards as white rounded cards, and buttons as pills using CSS.
- Do not add JS frameworks or npm packages. Plain CSS and vanilla JS only.

### 6.3 Typography
- Two fonts from Google Fonts, no more:
  - **Headings and big numbers:** Plus Jakarta Sans, weight 800, tight letter-spacing (about -0.03em), very large (clamp between 2.5rem and 6rem)
  - **Body and labels:** DM Sans, weight 400 and 500
- Small labels: UPPERCASE, 11 to 12 px, letter-spacing about 0.08em.
- Section headings: centred, bold, medium-large, with a small pill tag above them (for example "TOMORROW", "WHAT TO DO").
- Never use the default Streamlit font in visible elements.

### 6.4 Colour system (starting values; sample real colours from the reference screenshots with a colour picker and adjust)
- Page background: warm cream gradient from #F8EBD3 (top) to #FFFFFF (lower sections)
- Ink (text and primary buttons): #1A1A1A
- Muted text: #6B6459
- Card: #FFFFFF with 1px border #ECE3D3 and large radius (24 to 32 px)
- **Do not use green as the brand accent.** Green already means "Good" on the AQI scale, so using it for buttons would confuse the data. Primary buttons are dark ink pills. Colour appears on screen mainly through the AQI category colour.
- **Haze background by tomorrow's category** (transition the background with `transition: background 1.2s ease`):

| Category | Background top colour |
|---|---|
| Good | #F5EFDF |
| Satisfactory | #F6EBD0 |
| Moderate | #F1E0BC |
| Poor | #E8D3B0 |
| Very Poor | #D6C2A6 |
| Severe | #BDAC96 |

Keep text contrast readable on every background (check dark ink on the Severe colour).

### 6.5 AQI category colours (data colours, used only for AQI badges, bars and chart)

| Category | Range | Hex |
|---|---|---|
| Good | 0-50 | #00B050 |
| Satisfactory | 51-100 | #92D050 |
| Moderate | 101-200 | #FFFF00 (use dark text) |
| Poor | 201-300 | #FFC000 |
| Very Poor | 301-400 | #FF0000 |
| Severe | 401 and above | #C00000 |

Use dark text on yellow, light text on red and dark red. Never show colour alone: always show the category name too.

### 6.6 Components (match the reference style)
- **Hero headline:** huge, bold, centred, with an **inline pill** inside the sentence, for example: "Delhi's air tomorrow is [ pill with the category name in its AQI colour ]". The pill replaces the photo that the reference uses.
- **Primary action:** dark pill button, plus the "LABEL + small circular arrow button" pattern for secondary actions.
- **Cards:** white, thin border, large radius, generous padding, small bold title, short muted text.
- **Scale bar:** horizontal bar split into the six AQI colours with a marker for current and predicted AQI (like the progress bar in the reference).
- **Icons:** small inline SVG line icons only. **No emoji as icons.**
- Pagination dots or small pill indicators are fine where they help.

### 6.7 Layout
- Mobile-first. Must look good at 390 px width and at desktop width. Test both.
- Top to bottom on the **Live Forecast** tab:
  1. Slim top bar: small logo mark and name, plus a pill for "Live" or "Demo"
  2. Hero (animated): headline with inline pill, big count-up AQI number, scale bar
  3. Row of three cards: Current AQI, Tomorrow's prediction, Dominant pollutant
  4. "What you should do" section: pill tag, centred heading, precaution card for that category
  5. Chart: last 7 days of AQI plus tomorrow's prediction (Plotly, restyled to the palette, no default Plotly colours or grid clutter)
  6. Footer: disclaimer and data sources, small muted text
- **Demo Mode** tab: date picker limited to the test period, then a two-card layout showing predicted vs actual AQI, the error, and both categories.
- Footer text on every page: "General guidance only, not medical advice. Data: CPCB (training), Open-Meteo (live, modelled)."
- Hide empty sections gracefully. If live data fails, show a friendly card and a button to try Demo Mode.

### 6.8 Animations (only these, nothing else)
1. **Count-up number:** the AQI number counts from 0 to the value in about 1.2 seconds.
2. **Scale bar marker:** slides from the left to the value with ease-out, and the category pill colour fades to the right colour.
3. **Haze particles:** soft slow-drifting dots in the hero; the **number of dots follows PM2.5** (clean air = few, bad air = many). Cap the count so it stays smooth on a phone.
4. **Page background tint:** transitions smoothly between category colours.
5. **Fade-up reveal:** each section fades and rises 12 to 16 px once on load, with a small stagger.
- Durations 0.4 to 1.2 seconds, ease-out. Nothing loops except the slow particle drift.
- **Respect `prefers-reduced-motion`:** turn off all animation and show final values instantly.
- Animation must never block the content. The numbers must be readable even if JS fails.

### 6.9 Do NOT (these make a site look vibe-coded)
- No purple/blue gradients, no neon, no glassmorphism or heavy blur
- No emoji icons, no stock "AI sparkle" icons
- No grid of identical cards with icon + title + text as the whole page
- No default Streamlit look (visible header, hamburger menu, default font, default blue buttons)
- No more than two fonts, no more than one headline size per level
- No decorative animation that does not show data
- No dark mode for the MVP
- No placeholder text such as "Lorem ipsum" or "Welcome to our dashboard"

### 6.10 Precaution text (fixed table in `src/advice.py`, no AI-generated advice)

| Category | Precautions |
|---|---|
| Good | No restrictions. |
| Satisfactory | Sensitive people should watch for symptoms during long outdoor exertion. |
| Moderate | Sensitive groups should reduce heavy outdoor exercise. Keep medicines handy. |
| Poor | Avoid prolonged outdoor exertion. Children, elderly and patients should stay mostly indoors. Consider a mask outdoors. |
| Very Poor | Avoid outdoor exercise. Keep windows closed. Wear an N95 mask if going out. Use an air purifier if available. |
| Severe | Stay indoors. N95 mask for necessary travel. People with health conditions should consult a doctor if symptoms appear. |

### 6.11 Tone of voice
- Plain, calm, simple English. No scare language. Short sentences. No medical claims beyond the table above.

## 7. Code rules

- Python 3.10+. Follow PEP 8. Use clear names (`predicted_aqi`, not `x`).
- Every function has a one-line docstring. Add comments where the logic is not obvious.
- No hard-coded API keys, ever. Use `st.secrets` or environment variables. Make sure `.gitignore` covers `.streamlit/secrets.toml` before the first commit.
- Pin library versions in `requirements.txt`.
- Do not create files outside the structure above without asking.
- Test after each step: show me the command to run and the expected output.
- If something fails, explain the error in simple words, then fix it. Do not silently change the approach.

## 8. Build order (follow this, one step at a time)

**Day 1: model (Colab)**
1. Load `city_day.csv`, filter Delhi, inspect missing values and the date range
2. Clean the data
3. Build features with `src/features.py`
4. Time-based split, baseline, Linear Regression, Random Forest
5. Evaluate (MAE, RMSE, R2, category accuracy, graph)
6. Save the model and the test rows

**Day 2: app**
7. Create `src/breakpoints.py` and `src/aqi_calc.py` with the CPCB table I provide, and test it on a few known values
8. `src/data_fetch.py` for Open-Meteo
9. `src/predict.py` and `src/advice.py`
10. `app.py` with the Live Forecast tab
11. Push to GitHub

**Day 3: finish**
12. Demo Mode tab
13. Error handling and the footer disclaimer
14. Style pass (section 6): `ui_styles.py`, hide Streamlit chrome, fonts, colours, cards. Then `hero_component.py` with the animations. Test at 390 px and desktop width.
15. Deploy to Streamlit Community Cloud
16. Chatbot only if I say there is time

**Rule:** the model and the working app come first. Do not start the style pass until the app works end to end with plain Streamlit.

## 9. Out of scope for the MVP (do not build)

Other cities, merging CPCB data from 2021 onwards, CPCB live feed, automatic daily data collection, XGBoost, health profiles, city comparison, mobile app, user accounts, databases.

## 10. Honest limitations (keep in mind, they go in the report)

- Training data (Kaggle, CPCB-sourced) ends in 2020.
- Predictions are approximate. Sudden events like stubble burning and firecrackers are hard to predict.
- Live Open-Meteo values are modelled, so they can differ from the training data.
- Accuracy drops for later forecast days.
