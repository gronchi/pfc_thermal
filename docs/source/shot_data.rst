DIII-D shot data
================

Use the shot pipeline to turn shelf-probe measurements and an EFIT equilibrium
into a time-dependent load at the DiMES center. Live acquisition requires the
MDSplus Python client and access to the DIII-D data server.

Connection settings
-------------------

Configure the MDSplus server in any of three ways (checked in order):

1. Set the ``MDS_SERVER`` environment variable (and optionally ``EFIT_TREE``,
   defaulting to ``EFIT01``).
2. Copy ``pfc_thermal/diiid/local_settings.example.py`` to the git-ignored
   ``pfc_thermal/diiid/local_settings.py``.
3. Copy it to ``~/.config/pfc_thermal/local_settings.py`` outside the git
   repository so it is never affected by ``git pull`` or fresh clones.

Do not edit ``local_settings.example.py`` directly (it is tracked by git).
When no configuration is found, live-query commands warn and exit cleanly with
these setup instructions.

The examples do not include measured shot snapshots. Live results are saved
under the ignored ``examples/<example>/output/`` directory when an example needs to keep
its query provenance.

Generate the thermal inputs
---------------------------

.. code-block:: console

   pfc-diiid-analyze-shot 207742 --outdir output_207742

The default parallel heat flux uses the sheath factor, electron temperature
and field-aligned JSAT. The pipeline interpolates nearby shelf measurements
at the DiMES radius. Inspect the coverage, heat-flux source and bevel
orientation in the exported summary. When the machining helicity is known,
pass its sign with ``--bevel-helicity``. Omission leaves the orientation
unchecked.

The Langmuir reader takes probe R and Z from the shot tree and skips probes
with unusable coordinates. The nominal time trace uses the selected probes.
With at least five finite radial measurements and a positive peak, the analysis
also attempts an Eich fit to the exposure-averaged perpendicular heat flux on
the tilted sample. A successful fit contributes two estimates to the band:
its value at the DiMES center and its mean across the sample width. If the fit
is unavailable, the band uses the interpolated and nearest-probe estimates.

Run the thermal calculation
---------------------------

.. code-block:: console

   pfc-diiid-run-shot-thermal output_207742/shot_207742_dimes_thermal_input.csv --summary-json output_207742/shot_207742_dimes_summary.json --band

This command reads the exported files locally. The summary supplies the
effective tilt, and ``--band`` runs the low, nominal and high interpolation
cases. The thermal input contains time in seconds, parallel flux in W/m² and
the grazing angle in degrees. To use these columns in Python, see
:func:`~pfc_thermal.data_io.load_langmuir_time_series`. For an offline
example with synthetic data, see :doc:`quickstart`.
