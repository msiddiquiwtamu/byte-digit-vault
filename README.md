# Byte's Fine-Tuned Neural Digit Vault

A browser-based AI summer camp activity for 5th–6th grade students.

Byte begins with a small **starter-trained neural network** built in the browser using TensorFlow.js. Students then **fine-tune** Byte with their own handwriting. Every student drawing is automatically expanded into **21 training samples**: 1 original + 20 augmented copies with small rotations, shifts, and scale changes.

After fine-tuning, teams unlock a 3-door vault by drawing known **5-digit** codes one digit at a time. The door opens only if Byte recognizes each handwritten digit correctly.

## Default vault game

- Door 1 code: **27958** → reveals **NEURAL**
- Door 2 code: **85297** → reveals **VISION**
- Door 3 code: **92875** → reveals **MASTER**

Final phrase: **NEURAL VISION MASTER**

## Classroom guidance

Byte starts with built-in starter data for the required digits:

- 2
- 5
- 7
- 8
- 9

Suggested team fine-tuning target:
- Draw each required digit at least **2 different ways**
- Then click **Fine-Tune / Retrain Neural Network**
- Test Byte
- Start the vault challenge

Because augmentation is enabled, just 10 student drawings (2 each of 2, 5, 7, 8, 9) create **210 student fine-tuning samples**.

## Deployment

This is a static website. Upload these files to GitHub Pages:

- index.html
- styles.css
- script.js
- README.md

The app loads TensorFlow.js from a CDN, so classroom computers need internet access when loading the page. Training and prediction then run locally in the browser.
