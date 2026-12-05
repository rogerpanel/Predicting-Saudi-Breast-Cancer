PY ?= python3
.PHONY: all data test experiments report paper clean overleaf release tabpfn review refs wordcount calculator docx submission

all: data test experiments report paper

data:
	$(PY) scripts/download_tabular.py

test:
	$(PY) -m pytest -q tests

experiments:
	$(PY) experiments/run.py all 2>&1 | tee results/run_log.txt

report:
	$(PY) experiments/report.py

paper:
	cd paper && latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex supplementary.tex
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex supplementary.tex manuscript_anonymised.tex title_page.tex

clean:
	rm -rf results/*.csv results/*.npz results/*.json data/processed paper/generated paper/*.aux paper/*.log paper/*.bbl paper/*.blg paper/*.fls paper/*.fdb_latexmk paper/*.out

refs:       ## V1 reference check against Crossref -> docs/citation_report_v2.md (needs network)
	$(PY) scripts/check_refs.py

wordcount:  ## main-text and abstract word counts with all number macros expanded (targets: 3,000 / 250)
	$(PY) scripts/wordcount.py

calculator: ## worked example from the published coefficients
	$(PY) tools/calculator.py --age 45 --postmeno 0 --er 0 --pr 0 --her2 1 --histo idc --t-cat 2 --n-pos 1 --local-g3 0.367

overleaf:   ## self-contained Overleaf project: all manuscript sources + editable author files + guide
	rm -rf dist/overleaf dist/overleaf.zip && mkdir -p dist/overleaf
	cd paper && cp -r *.tex main.aux supplementary.aux refs.bib sections figures generated ../dist/overleaf/
	cp paper/overleaf/OVERLEAF_README.md dist/overleaf/
	rm -f dist/overleaf/generated/*.png
	cd dist/overleaf && zip -qr ../overleaf.zip . && cd .. && rm -rf overleaf

release:    ## full named archive of the repository (no data, no npz)
	mkdir -p dist && git archive --format=zip --prefix=Predicting-Saudi-Breast-Cancer/ -o dist/Predicting-Saudi-Breast-Cancer.zip HEAD

tabpfn:     ## optional TabPFN rung: export HF_TOKEN=... (licence accepted at huggingface.co/Prior-Labs) first
	$(PY) -m pip install "tabpfn>=2"
	$(PY) experiments/run.py e2opt e3 e5 e7 && $(PY) experiments/report.py && $(MAKE) paper

review:     ## reviewer archive: committed files minus export-ignore paths, owner name removed
	rm -rf dist/reviewer-package dist/reviewer-package.zip && mkdir -p dist
	git archive --format=tar --prefix=reviewer-package/ HEAD | tar -x -C dist
	cd dist/reviewer-package && rm -f paper/authors.tex paper/authors_titlepage.tex paper/author_declarations.tex \
	  paper/title_page.tex paper/title_page.pdf paper/main.pdf paper/supplementary.pdf \
	  docs/submission/title_page.docx docs/submission/cover_letter.docx scripts/make_docx.js && \
	  sed -i '/family-names/,/affiliation/c\  - name: "Anonymous (withheld for double-anonymised review)"' CITATION.cff && \
	  sed -i 's/^Copyright (c) 2026 .* of "/Copyright (c) 2026 The authors of "/' LICENSE
	cd dist/reviewer-package && sed -i '/badge.svg/d' README.md && \
	  grep -rIl "rogerpanel" . | xargs -r sed -i 's#https://github.com/rogerpanel/Predicting-Saudi-Breast-Cancer#[repository link withheld for review]#g; s#rogerpanel#[owner]#g'
	cd dist && zip -qr reviewer-package.zip reviewer-package && rm -rf reviewer-package

submission: ## upload set for Breast Cancer Research and Treatment -> dist/submission/ (run make paper docx first)
	$(PY) scripts/make_submission.py

docx:       ## Word title page and cover letter for the submission system (needs node and the docx package)
	PY=$(PY) NODE_PATH=$$(npm root -g) node scripts/make_docx.js
