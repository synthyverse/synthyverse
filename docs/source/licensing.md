# Licensing

The base `synthyverse` package is distributed under the MIT License.

Some implementations are based on third-party projects. Package-level
third-party attribution, license, NOTICE, and modification details are kept in
`THIRD_PARTY_NOTICES.md`. The third-party license texts are distributed in
`LICENSES/`.

The base install excludes the optional `ctgan` and `tabpfn` dependencies:

```bash
pip install synthyverse
```

## CTGAN and TVAE

To use CTGAN or TVAE, install the optional extra:

```bash
pip install "synthyverse[ctgan]"
```

That extra installs the third-party `ctgan` package. `ctgan` is distributed
under the Business Source License, not the MIT License. Review the `ctgan`
license terms before installing or using `CTGANGenerator` or `TVAEGenerator`,
especially for service or production use.

The CTGAN license text is kept in `LICENSES/CTGAN-BSL-1.1.txt` for reference.

## TabPFN

To use `TabPFNGenerator`, install the optional extra:

```bash
pip install "synthyverse[tabpfn]"
```

The `tabpfn` code is [Apache-2.0 licensed](https://github.com/PriorLabs/TabPFN/blob/main/LICENSE).
Model weights are licensed separately and may restrict commercial or production
use. Review the [license for your model version](https://docs.priorlabs.ai/models#tabpfn-model-license)
before using `TabPFNGenerator`.
