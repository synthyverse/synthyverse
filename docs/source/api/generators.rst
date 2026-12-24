Generators
==========

Low-level generators inherit from :class:`~synthyverse.generators.base.BaseGenerator` and expose a common ``fit`` / ``generate`` interface. Shared preprocessing, constraints, and schema restoration are handled by :class:`~synthyverse.generators.base.DataProcessor` or the higher-level :class:`~synthyverse.generators.base.SynthyverseGenerator` wrapper.

The base MIT-licensed install excludes CTGAN-backed functionality. Install ``synthyverse[ctgan]`` and review the third-party ``ctgan`` Business Source License before using ``CTGANGenerator`` or ``TVAEGenerator``.

For detailed examples of low-level generators, preprocessing, persistence, and wrappers, see the :doc:`../in_depth_usage` guide.

.. toctree::
   :maxdepth: 1
   :titlesonly:

   generators/base
   generators/arf
   generators/ctgan
   generators/cdtd
   generators/tabargn
   generators/tabbyflow
   generators/forestdiffusion
   generators/smote
   generators/tabddpm
   generators/tabcascade
   generators/tabdiff
   generators/tabpfn
   generators/tabsyn
   generators/tvae
   generators/univariate
   generators/xgbddpm
   generators/xgbdiffusion
   generators/utrees
   generators/synthpop
