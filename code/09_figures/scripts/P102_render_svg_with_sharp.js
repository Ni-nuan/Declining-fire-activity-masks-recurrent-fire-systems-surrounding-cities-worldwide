const path = require("path");
const sharp = require("sharp");

const [source, target, widthText] = process.argv.slice(2);
if (!source || !target || !widthText) {
  throw new Error("Usage: node P102_render_svg_with_sharp.js SOURCE TARGET WIDTH");
}

const width = Number.parseInt(widthText, 10);
if (!Number.isFinite(width) || width < 200) {
  throw new Error(`Invalid output width: ${widthText}`);
}

sharp(source, { density: 144, limitInputPixels: false })
  .resize({ width, fit: "inside", withoutEnlargement: false })
  .png({ compressionLevel: 9, adaptiveFiltering: true })
  .toFile(target)
  .then(() => process.stdout.write(`${path.basename(target)}\n`))
  .catch((error) => {
    process.stderr.write(`${error.stack || error}\n`);
    process.exit(1);
  });
