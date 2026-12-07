# Background Remover

Removes the background from images **entirely in the browser**. The AI runs on the user's own device.
Images are never uploaded. There is no server and there are no API costs.

## Upload to GitHub

1. Create a new repository on GitHub (for example `background-remover`, public).
2. In the repository, click **Add file → Upload files**.
3. Drag in the **contents** of this folder (not the folder itself). These files and folders must be included:
   - `index.html`
   - `favicon.svg`
   - `README.md`
   - folder `css`
   - folder `js`
   - folder `vendor` (contains the AI runtime; the largest file is about 22 MB)
4. Click **Commit changes** at the bottom.

## Enable GitHub Pages

1. In the repository, go to **Settings → Pages**.
2. Under **Source**, choose "Deploy from a branch".
3. Under **Branch**, choose `main` and the folder `/ (root)`, then click **Save**.
4. After a minute or two the site is available at `https://YOURNAME.github.io/REPOSITORYNAME/`.

## How it works

- Model: BiRefNet Lite (ONNX, MIT license) from `onnx-community/BiRefNet_lite-ONNX`.
- On the **first visit** the model is downloaded once (about 115 MB with WebGPU, about 224 MB without) and stored in the browser. After that the page opens instantly.
- Runtime: ONNX Runtime Web (MIT license), included in the `vendor` folder.
- WebGPU is fast. Without WebGPU the page switches automatically to a slower compatibility mode.
- The heavy computation runs in a Web Worker so the page stays smooth.
- Only the model is fetched from `huggingface.co`. Your images stay on your device.

## Notes

- Very large images are scaled down to at most 24 megapixels (12 on phones) so memory is enough.
- The result is saved as a PNG with transparency at the full resolution of the (possibly scaled-down) image.
- Licenses: see `vendor/LICENSE-onnxruntime-web.txt`. The model is under the MIT license.
