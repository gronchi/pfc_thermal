SPHINXBUILD ?= python -m sphinx
SPHINXOPTS ?= -W

.PHONY: help Makefile
help:
	@$(SPHINXBUILD) -M help source build $(SPHINXOPTS)

%: Makefile
	@$(SPHINXBUILD) -M $@ source build $(SPHINXOPTS) $(O)
