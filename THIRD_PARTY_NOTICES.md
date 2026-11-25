# Third-party notices

No overall license has been chosen for the original TBCatch project code. Retaining a dependency's license does not license the entire project under the same terms.

- **Microsoft BEATs:** upstream code is vendored under `research/src/vendor_beats/`, with its MIT `LICENSE`. `research/assets_v5.json` records pinned URLs, hashes and relative-import modifications. Model-weight provenance and terms are separate; weights are not committed.
- **Prior Labs TabPFN:** the research uses TabPFN 2.0.9. Its pretrained weights have separate terms, available locally under `research/pretrained/v5/TABPFN_LICENSE.txt`; weights are excluded. The public app does not ship the TabPFN research winner. Built with PriorLabs-TabPFN.
- **TBCatch reference UI:** `prototype/static/index.html`, `app.js`, `style.css`, `check.css`, and referenced artwork/SVGs are adapted from [Erin-js/TBCatch at `be528d431601dfe26c7cad231726f6eb6e92ca80`](https://github.com/Erin-js/TBCatch/tree/be528d431601dfe26c7cad231726f6eb6e92ca80), reused with the project owner's explicit permission. This permission is specific to this project; it does not replace third-party licenses.
- **8B softlife template:** original reference attribution, MIT; `prototype/static/assets/template-LICENSE` and `template-CREDITS.md`. The current screen uses the reference's custom maroon/cream layout, not the old GSAP/Lenis motion assets.
- **Bricolage Grotesque:** SIL OFL; `prototype/static/assets/Bricolage-OFL.txt` accompanies the font.
- **ppg-js 0.3.0:** MIT; local browser bundle and license under `prototype/static/vendor/`.
- **Illustrations:** generated using built-in image_gen; prompts/provenance in `prototype/illustration_revision_v2.json`. They are illustrative assets, not patient photos.
- **CODA dataset and research recordings:** not redistributed. Obtain access and follow the source's data-use terms. Embedded demo audio and real cough fixtures are excluded even though they were previously available on this laptop.
- **Other downloaded research references and PPG datasets:** kept locally and excluded from Git. Demo PPG comes from [Welltory's CC0 dataset at `3b506e9`](https://github.com/Welltory/welltory-ppg-dataset/tree/3b506e9c97c45b89695e87f1d667fe8a033e24fa); it is not a CODA participant measurement or a paired patient record.
