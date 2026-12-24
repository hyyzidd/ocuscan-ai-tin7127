/**
 * Curated Medical Anterior Eye Image Dataset Generator (64x64 RGB)
 * Classes:
 *   0: Normal (Clear pupil & clean sclera)
 *   1: Cataract (Central lens clouding / nuclear & cortical opacity)
 *   2: Conjunctivitis (Diffuse scleral vascular hyperemia / red-eye inflammation)
 *   3: Pterygium (Wedge-shaped fibrovascular growth encroaching across corneal limbus)
 *
 * Outputs:
 *   - data/dataset_rgb.bin (1200 x 64 x 64 x 3 uint8)
 *   - data/dataset_manifest.json (labels, stratified Train/Val/Test split, metadata)
 *   - data/samples/*.png (12 held-out Test PNG images for visual inspection & UI demo)
 */

const fs = require('fs');
const path = require('path');
const { PNG } = require('pngjs');
const {
  IMG_SIZE,
  CLASSES,
  createRng,
  randUniform,
  randNormal,
  clampByte
} = require('./image_utils');

const ROOT_DIR = path.resolve(__dirname, '..', '..');
const DATA_DIR = path.join(ROOT_DIR, 'data');
const SAMPLES_DIR = path.join(DATA_DIR, 'samples');

const SAMPLES_PER_CLASS = 300;
const TOTAL_SAMPLES = SAMPLES_PER_CLASS * CLASSES.length; // 1200

const IRIS_PALETTES = [
  [58, 36, 24],   // Dark brown
  [92, 58, 34],   // Medium brown
  [118, 86, 44],  // Hazel
  [74, 96, 118],  // Grey-blue
  [68, 88, 62]    // Olive-hazel
];

const SKIN_PALETTES = [
  [218, 174, 144],
  [190, 142, 108],
  [158, 110, 78],
  [124, 82, 56]
];

/**
 * Render one synthetic 64x64 anterior eye image with realistic anatomical & optical variations.
 */
function renderEyeImage(classId, rng) {
  const rgb = new Float32Array(IMG_SIZE * IMG_SIZE * 3);

  const cx = IMG_SIZE / 2 + randUniform(rng, -3.5, 3.5);
  const cy = IMG_SIZE / 2 + randUniform(rng, -2.5, 2.5);
  const irisR = randUniform(rng, 14.0, 17.5);
  const pupilR = randUniform(rng, 5.2, 8.0);
  const lidOpenTop = randUniform(rng, 14.5, 19.5);
  const lidOpenBot = randUniform(rng, 14.5, 19.5);

  const irisBase = IRIS_PALETTES[Math.floor(rng() * IRIS_PALETTES.length)];
  const skinBase = SKIN_PALETTES[Math.floor(rng() * SKIN_PALETTES.length)];
  const scleraBase = [
    randUniform(rng, 224, 244),
    randUniform(rng, 214, 236),
    randUniform(rng, 206, 228)
  ];

  const exposure = randUniform(rng, 0.84, 1.16);
  const warmShift = randUniform(rng, -8, 10);
  const glintX = cx + randUniform(rng, -4.5, 4.5);
  const glintY = cy + randUniform(rng, -4.5, 1.5);
  const glintRadius = randUniform(rng, 1.4, 2.5);
  const glintStrength = randUniform(rng, 0.45, 0.95);

  // Class-specific pathology parameters
  const cataractSeverity = classId === 1 ? randUniform(rng, 0.42, 0.95) : 0;
  const cataractYellowing = classId === 1 ? randUniform(rng, 0.0, 0.22) : 0;
  const cataractBlurEdge = classId === 1 ? randUniform(rng, 1.4, 2.8) : 0.7;

  // Conjunctivitis blood vessel network
  const vesselCount = classId === 2 ? Math.floor(randUniform(rng, 14, 24)) : Math.floor(randUniform(rng, 1, 4));
  const vessels = [];
  for (let v = 0; v < vesselCount; v++) {
    const side = rng() < 0.5 ? -1 : 1;
    const angle = randUniform(rng, -0.55, 0.55) + (side === -1 ? Math.PI : 0);
    const freq = randUniform(rng, 0.25, 0.65);
    const phase = randUniform(rng, 0, Math.PI * 2);
    const width = classId === 2 ? randUniform(rng, 0.6, 1.3) : randUniform(rng, 0.35, 0.55);
    vessels.push({ angle, freq, phase, width });
  }
  const diffuseRedness = classId === 2 ? randUniform(rng, 0.28, 0.58) : randUniform(rng, 0.0, 0.06);

  // Pterygium wedge parameters (growing from nasal/left or temporal/right canthus across limbus)
  const pterySide = rng() < 0.72 ? -1 : 1; // usually nasal
  const pteryApexDist = classId === 3 ? randUniform(rng, 4.5, 10.5) : 99;
  const pteryBaseHalfAngle = classId === 3 ? randUniform(rng, 0.38, 0.62) : 0;
  const pteryOffsetY = randUniform(rng, -2.0, 2.0);
  const pteryThickness = classId === 3 ? randUniform(rng, 0.62, 0.92) : 0;

  // Iris fiber phases
  const fiberPhase = randUniform(rng, 0, Math.PI * 2);
  const fiberFreq = randUniform(rng, 16, 26);

  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      const dx = x - cx;
      const dy = y - cy;
      const dist = Math.hypot(dx, dy);
      const theta = Math.atan2(dy, dx);

      // Eyelid aperture curve
      const horizFactor = (dx / 29.0) * (dx / 29.0);
      const topLimit = cy - lidOpenTop * Math.max(0.05, 1.0 - 0.78 * horizFactor);
      const botLimit = cy + lidOpenBot * Math.max(0.05, 1.0 - 0.78 * horizFactor);
      const inEyeAperture = y >= topLimit && y <= botLimit;

      let r, g, b;

      if (!inEyeAperture) {
        // Eyelid skin with subtle shading & lash shadow near aperture
        const distToLid = Math.min(Math.abs(y - topLimit), Math.abs(y - botLimit));
        const lashShadow = distToLid < 2.2 ? 0.62 + 0.15 * distToLid : 1.0;
        const skinShade = 1.0 - 0.12 * Math.abs(dx / 32.0);
        r = skinBase[0] * lashShadow * skinShade;
        g = skinBase[1] * lashShadow * skinShade;
        b = skinBase[2] * lashShadow * skinShade;
        if (classId === 2) {
          // Slight blepharitis/palpebral redness around margin
          const marginInflam = Math.max(0, 1 - distToLid / 4.5) * 0.25;
          r = r * (1 - marginInflam) + 210 * marginInflam;
          g = g * (1 - marginInflam) + 115 * marginInflam;
          b = b * (1 - marginInflam) + 110 * marginInflam;
        }
      } else {
        // Sclera base
        const scleraCurveShade = 1.0 - 0.14 * Math.min(1, dist / 34.0);
        const topLidShadow = y - topLimit < 2.5 ? 0.78 + 0.08 * (y - topLimit) : 1.0;
        r = scleraBase[0] * scleraCurveShade * topLidShadow;
        g = scleraBase[1] * scleraCurveShade * topLidShadow;
        b = scleraBase[2] * scleraCurveShade * topLidShadow;

        // Scleral redness / vessels (especially strong in Conjunctivitis)
        if (dist > irisR * 0.92) {
          // Diffuse hyperemia
          r = r * (1 - diffuseRedness * 0.35) + 225 * (diffuseRedness * 0.35);
          g = g * (1 - diffuseRedness * 0.65) + 78 * (diffuseRedness * 0.65);
          b = b * (1 - diffuseRedness * 0.7) + 74 * (diffuseRedness * 0.7);

          // Branching vessels
          let vesselIntensity = 0;
          for (let v = 0; v < vessels.length; v++) {
            const vs = vessels[v];
            const angDiff = Math.atan2(Math.sin(theta - vs.angle), Math.cos(theta - vs.angle));
            const wiggle = 0.09 * Math.sin(dist * vs.freq + vs.phase);
            const dArc = Math.abs(angDiff - wiggle) * dist;
            if (dArc < vs.width) {
              vesselIntensity = Math.max(vesselIntensity, 1.0 - dArc / vs.width);
            }
          }
          if (vesselIntensity > 0) {
            const strength = classId === 2 ? 0.75 * vesselIntensity : 0.28 * vesselIntensity;
            r = r * (1 - strength) + 198 * strength;
            g = g * (1 - strength) + 38 * strength;
            b = b * (1 - strength) + 42 * strength;
          }
        }

        // Iris & Limbus
        if (dist <= irisR + 1.2) {
          const limbusBlend = dist > irisR - 1.2 ? Math.max(0, Math.min(1, (irisR + 1.2 - dist) / 2.4)) : 1.0;
          const radialFibers = 0.86 + 0.14 * Math.sin(theta * fiberFreq + fiberPhase + dist * 0.4);
          const collarette = dist > pupilR + 1.5 && dist < pupilR + 4.5 ? 1.12 : 0.96;
          const limbusDark = dist > irisR - 2.0 ? 0.72 : 1.0;

          let ir = irisBase[0] * radialFibers * collarette * limbusDark;
          let ig = irisBase[1] * radialFibers * collarette * limbusDark;
          let ib = irisBase[2] * radialFibers * collarette * limbusDark;

          // Pupil region
          if (dist <= pupilR + cataractBlurEdge) {
            const pBlend = 1.0 - Math.max(0, Math.min(1, (dist - (pupilR - cataractBlurEdge)) / (2 * cataractBlurEdge)));
            // Healthy pupil is deep dark; Cataract pupil has milky/nuclear/cortical opacity
            let pr = 16;
            let pg = 15;
            let pb = 18;

            if (classId === 1) {
              const radialNorm = Math.min(1, dist / Math.max(1, pupilR));
              const nuclearGlow = Math.exp(-radialNorm * radialNorm * 1.4);
              const corticalSpoke = 0.85 + 0.15 * Math.sin(theta * 9 + fiberPhase);
              const cloudVal = (135 + 95 * cataractSeverity * nuclearGlow) * corticalSpoke;
              pr = pr * (1 - cataractSeverity) + (cloudVal + 18 * cataractYellowing) * cataractSeverity;
              pg = pg * (1 - cataractSeverity) + (cloudVal + 8 * cataractYellowing) * cataractSeverity;
              pb = pb * (1 - cataractSeverity) + (cloudVal - 22 * cataractYellowing) * cataractSeverity;
            }

            ir = ir * (1 - pBlend) + pr * pBlend;
            ig = ig * (1 - pBlend) + pg * pBlend;
            ib = ib * (1 - pBlend) + pb * pBlend;
          }

          r = r * (1 - limbusBlend) + ir * limbusBlend;
          g = g * (1 - limbusBlend) + ig * limbusBlend;
          b = b * (1 - limbusBlend) + ib * limbusBlend;
        }

        // Pterygium fibrovascular wing invading cornea from lateral/nasal side
        if (classId === 3) {
          const px = (x - (cx + pterySide * pteryApexDist)) * (-pterySide);
          // px > 0 means towards outer canthus from apex
          if (px >= -1.5) {
            const wingHalfH = Math.max(0.8, 1.4 + Math.max(0, px) * Math.tan(pteryBaseHalfAngle));
            const py = Math.abs(y - (cy + pteryOffsetY));
            if (py <= wingHalfH) {
              const edgeSoft = Math.max(0, Math.min(1, 1.0 - py / wingHalfH));
              const apexSoft = px < 2.0 ? Math.max(0, (px + 1.5) / 3.5) : 1.0;
              const striation = 0.85 + 0.15 * Math.sin((y - cy) * 2.4 + x * 0.25);
              const mask = Math.min(1, edgeSoft * apexSoft * pteryThickness * 1.35);

              // Fibrovascular tissue: pinkish-white head + vascularized body
              const headWhite = px < 5.0 ? 0.65 : 0.3;
              const tr = (232 * headWhite + 205 * (1 - headWhite)) * striation;
              const tg = (198 * headWhite + 112 * (1 - headWhite)) * striation;
              const tb = (196 * headWhite + 116 * (1 - headWhite)) * striation;

              r = r * (1 - mask) + tr * mask;
              g = g * (1 - mask) + tg * mask;
              b = b * (1 - mask) + tb * mask;
            }
          }
        }

        // Specular corneal glint (occurs in all classes; adds natural challenge)
        const glintDist = Math.hypot(x - glintX, y - glintY);
        if (glintDist < glintRadius * 1.6) {
          const gMask = Math.exp(-(glintDist * glintDist) / (glintRadius * glintRadius)) * glintStrength;
          r = r * (1 - gMask) + 252 * gMask;
          g = g * (1 - gMask) + 252 * gMask;
          b = b * (1 - gMask) + 255 * gMask;
        }
      }

      // Global exposure, color temp, and sensor noise
      const noise = randNormal(rng, 0, 4.2);
      const outIdx = (y * IMG_SIZE + x) * 3;
      rgb[outIdx] = r * exposure + warmShift + noise;
      rgb[outIdx + 1] = g * exposure + noise;
      rgb[outIdx + 2] = b * exposure - warmShift * 0.5 + noise;
    }
  }

  // Optional mild optical defocus blur (3x3 box blend) on 35% of images
  const outBytes = new Uint8Array(IMG_SIZE * IMG_SIZE * 3);
  const doBlur = rng() < 0.35;
  const blurWeight = doBlur ? randUniform(rng, 0.15, 0.4) : 0;

  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      const idx = (y * IMG_SIZE + x) * 3;
      for (let c = 0; c < 3; c++) {
        let val = rgb[idx + c];
        if (doBlur && x > 0 && x < IMG_SIZE - 1 && y > 0 && y < IMG_SIZE - 1) {
          const nb =
            (rgb[((y - 1) * IMG_SIZE + x) * 3 + c] +
              rgb[((y + 1) * IMG_SIZE + x) * 3 + c] +
              rgb[(y * IMG_SIZE + x - 1) * 3 + c] +
              rgb[(y * IMG_SIZE + x + 1) * 3 + c]) *
            0.25;
          val = val * (1 - blurWeight) + nb * blurWeight;
        }
        outBytes[idx + c] = clampByte(val);
      }
    }
  }

  return outBytes;
}

function saveRgbAsPng(rgbBytes, filePath) {
  const png = new PNG({ width: IMG_SIZE, height: IMG_SIZE });
  for (let i = 0; i < IMG_SIZE * IMG_SIZE; i++) {
    png.data[i * 4] = rgbBytes[i * 3];
    png.data[i * 4 + 1] = rgbBytes[i * 3 + 1];
    png.data[i * 4 + 2] = rgbBytes[i * 3 + 2];
    png.data[i * 4 + 3] = 255;
  }
  const buffer = PNG.sync.write(png);
  fs.writeFileSync(filePath, buffer);
}

function shuffleWithRng(arr, rng) {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function main() {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.mkdirSync(SAMPLES_DIR, { recursive: true });

  const rng = createRng(71272026);
  const perImageBytes = IMG_SIZE * IMG_SIZE * 3;
  const datasetBuffer = Buffer.alloc(TOTAL_SAMPLES * perImageBytes);
  const labels = new Array(TOTAL_SAMPLES);

  const trainIndices = [];
  const valIndices = [];
  const testIndices = [];

  let cursor = 0;
  for (let classId = 0; classId < CLASSES.length; classId++) {
    const classIndices = [];
    for (let i = 0; i < SAMPLES_PER_CLASS; i++) {
      const imgBytes = renderEyeImage(classId, rng);
      Buffer.from(imgBytes).copy(datasetBuffer, cursor * perImageBytes);
      labels[cursor] = classId;
      classIndices.push(cursor);
      cursor++;
    }

    // Stratified 70% Train (210), 15% Val (45), 15% Test (45)
    const shuffled = shuffleWithRng(classIndices, rng);
    trainIndices.push(...shuffled.slice(0, 210));
    valIndices.push(...shuffled.slice(210, 255));
    testIndices.push(...shuffled.slice(255, 300));
  }

  const finalTrain = shuffleWithRng(trainIndices, rng);
  const finalVal = shuffleWithRng(valIndices, rng);
  const finalTest = shuffleWithRng(testIndices, rng);

  // Export 3 held-out Test PNG images per class (12 samples total) for live demo & inspection
  const sampleFiles = [];
  for (let classId = 0; classId < CLASSES.length; classId++) {
    const classTest = testIndices.filter((idx) => labels[idx] === classId).slice(0, 3);
    classTest.forEach((sampleIdx, k) => {
      const slice = datasetBuffer.subarray(sampleIdx * perImageBytes, (sampleIdx + 1) * perImageBytes);
      const filename = `${CLASSES[classId].name.toLowerCase()}_test_${k + 1}.png`;
      const outPath = path.join(SAMPLES_DIR, filename);
      saveRgbAsPng(slice, outPath);
      sampleFiles.push({
        filename,
        classId,
        className: CLASSES[classId].name,
        labelId: CLASSES[classId].labelId,
        datasetIndex: sampleIdx
      });
    });
  }

  fs.writeFileSync(path.join(DATA_DIR, 'dataset_rgb.bin'), datasetBuffer);
  const manifest = {
    project: 'OcuScan AI',
    imageSize: IMG_SIZE,
    channels: 3,
    totalSamples: TOTAL_SAMPLES,
    samplesPerClass: SAMPLES_PER_CLASS,
    classes: CLASSES.map((c) => ({ id: c.id, name: c.name, labelId: c.labelId })),
    splits: {
      train: finalTrain,
      val: finalVal,
      test: finalTest
    },
    labels,
    sampleFiles,
    generatedAt: new Date().toISOString()
  };
  fs.writeFileSync(path.join(DATA_DIR, 'dataset_manifest.json'), JSON.stringify(manifest, null, 2));

  console.log(`[OcuScan Dataset] Generated ${TOTAL_SAMPLES} medical eye images (${IMG_SIZE}x${IMG_SIZE} RGB).`);
  console.log(`[OcuScan Dataset] Stratified Split -> Train: ${finalTrain.length}, Val: ${finalVal.length}, Test: ${finalTest.length}`);
  console.log(`[OcuScan Dataset] Saved ${sampleFiles.length} held-out PNG samples to data/samples/`);
}

if (require.main === module) {
  main();
}

module.exports = { renderEyeImage, saveRgbAsPng };
