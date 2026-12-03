# Documentation Guide
All the commands in here are assumed to be run from within the `docs` directory.
## Prerequisites
Install the package with everything needed to build the docs. The docs tools need
Python 3.9 or newer, so this target uses Python 3.12:
```bash
(cd .. && make install-docs)
```

Maintainers will additionally require an installation including `detectron2` for the release, however it is not necessary for contributors. This isn't handled in requirements because the version you'll need depends on your GPU/hardware. For installing `detectron2`, follow the [instructions](https://detectron2.readthedocs.io/en/latest/tutorials/install.html).

## Build the Docs
The `sphinx` documentation generator provides a Makefile. To build the `html` documentation without running python files (tutorials) use:
``` 
make html-noplot
```
This is the recommended way to locally build the docs before creating a PR and will put the build `.html` files inside `docs/build`. Since above command uses caching to speed up the build, some warnings may not appear after the initial build. It is therefore advisable to do a clean build from time to time by running:
```
make clean-html-noplot
```
The built docs can be viewed by calling:
```bash
make serve-local
```
For building the full docs with python files (including tutorials), run (usually not necessary during development):
```bash
make html
```


## Deploy the Docs

The docs are built and published by an internal release workflow run by the Lightly
team. That workflow runs `make install-uv` and `make install-pinned-extras`, which
install the same packages as `make install-docs` plus the `dev` group. It then installs
the packages that some tutorials need but that aren't in the docs requirements:
`detectron2` and `albumentationsx`.

If you add a tutorial that imports a package outside `make install-docs`, list it here
and tell a maintainer, so the release workflow installs it too. Otherwise the next
docs release fails at `make html`.
