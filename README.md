# Background Remover

Removes the background from images **entirely in the browser**. The AI runs on the user's own device.
Images are never uploaded. There is no server, no account and no tracking.

## Upload to GitHub

1. Create a new repository on GitHub (for example `background-remover`, public).
2. In the repository, click **Add file → Upload files**.
3. Drag in the **contents** of this folder (not the folder itself). These files and folders must be included:
   - `index.html`, `favicon.svg`, `README.md`
   - folder `css`
   - folder `js`
   - folder `models` (the AI model parts, about 180 MB in total)
   - folder `vendor` (the AI runtime, the largest file is about 22 MB)
4. Click **Commit changes** at the bottom.

## Enable GitHub Pages

1. In the repository, go to **Settings → Pages**.
2. Under **Source**, choose "Deploy from a branch".
3. Under **Branch**, choose `main` and the folder `/ (root)`, then click **Save**.
4. After a minute or two the site is available at `https://YOURNAME.github.io/REPOSITORYNAME/`.

## How it works

- Three AI models, chosen automatically (and switchable at the top right): **RMBG-1.4** (best quality), **IS-Net** (balanced) and **U²-Netp** (small, fast). The page remembers which one works on the device and recommends it.
- IS-Net and U²-Netp are stored in the `models` folder (IS-Net in four parts, because GitHub allows at most 100 MB per file). RMBG-1.4 is downloaded once from `huggingface.co`.
- The model is downloaded once on the first visit (about 180 MB) and stored in the browser. After that the page opens instantly.
- Runtime: ONNX Runtime Web, included in the `vendor` folder. WebGPU is fast; without it the page switches automatically to a slower compatibility mode.
- The heavy computation runs in a Web Worker so the page stays smooth.
- The only connection to another server is the one-time download of RMBG-1.4 from Hugging Face. No image data is ever sent anywhere.

## Notes

- Very large images are scaled down to at most 24 megapixels (12 on phones) so memory is enough.
- The result is saved as a PNG with transparency at the full resolution of the (possibly scaled-down) image.

## Licenses

- ONNX Runtime Web: MIT (`vendor/LICENSE-onnxruntime-web.txt`). The file `vendor/ort.webgpu.min.mjs` has one small change (it asks the graphics card for its maximum number of storage buffers).
- Models: IS-Net and U²-Netp are Apache-2.0. **RMBG-1.4 is free for non-commercial use only.** See `models/LICENSES.txt`.
