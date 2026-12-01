Setting up a Sonata simulation
==============================

Neurodamus now supports the SONATA open-source format for its input and output files.

The full specification, including BBP extensions, is available at the BBP Circuit Documentation
pages
https://sonata-extension.readthedocs.io/en/latest/sonata_overview.html.

The Sonata specification prescribes the file format for all Simulation inputs and outputs, as
depicted in the following image:

.. image:: img/neurodamus.svg

In general, the files and software needed to run a simulation are described in:

.. image:: img/required_files_and_software.drawio.svg

The Sonata simulation input files
---------------------------------

Neurodamus CLI expects a simulation configuration file which can provide all the settings, namely
the definition of the circuit and the parameters of the simulation.

This file is the successor of the BlueConfig, but with some important changes.

Contrary to BlueConfig the Sonata simulation config only deals with the simulation parameters,
leaving out the details of the circuit, in particular the location of the composing files.

For the complete reference please refer to `sonata_simulation documentation
<https://sonata-extension.readthedocs.io/en/latest/sonata_simulation.html>`_

As an example let's consider an Hippocampus sample simulation (
`Hippocampus-mini-simultion-config <https://github.com/BlueBrain/blueconfigs/blob/main/sonataconf-quick-hip-multipopulation/simulation_config.json>`__)

Fundamental simulation parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

+-------------------------------------------+-----------------------------------------------+
| Sonata Config                             | BlueConfig                                    |
+-------------------------------------------+-----------------------------------------------+
|                                           |                                               |
| .. code-block:: json                      | .. code-block:: console                       |
|                                           |                                               |
|   "run": {                                |   Run Default                                 |
|   "tstop": 100.0,                         |   {                                           |
|     "dt": 0.025,                          |     Duration 100                              |
|     "random_seed": 264118,                |     Dt 0.025                                  |
|   },                                      |     BaseSeed 264118                           |
|                                           |                                               |
|   "target_simulator": "NEURON",           |     Simulator NEURON                          |
|   "network": "circuit_config.json",       |     # BlueConfig had circuit defs inline      |
|   "node_sets_file": "node_sets.json",     |     TargetFile mooc-circuit/user.target       |
|   "node_set": "most_central_100_SP_PC",   |     CircuitTarget hippocampus_neurons:central |
|                                           |                                               |
|   "output": {                             |     OutputRoot output                         |
|     "output_dir": "output_sonata",        |                                               |
|     "spikes_file": "out.h5",              |     RNGMode Random123  # deprecated           |
|     "spikes_sort_order": "by_time"        |     RunMode RR         # deprecated. use CLI  |
|   },                                      |   }                                           |
|                                           |                                               |
+-------------------------------------------+-----------------------------------------------+

The top of the file specifies the fundamental simulation parameters. In particular the `run` block
must exist and set tstop and dt. Moreover, the `target_simulator` block is a top-level entity now,
which defaults to NEURON.

The second block selects which circuit is to be simulated. This is the main difference wrt BlueConfig.
`network` should point to the circuit config file which, as showing in the diagram, contains
information about the location of the files building it up. Therefore this entry replaces all
entries specifying circuit files, namely `MorphologyPath`, `MorphologyType`,
`METypePath`, `MEComboInfoFile`, `CellLibraryFile`, `nrnPath`.

There will likely be such files available per circuit, but the user may define himself a custom one.
Please refer to the `Additional Examples`_ section.

`node_sets_file` should point to a file defining Sonata nodesets. More on ths in the next section.

The `nodeset` is basically the selection of nodes (defined in the node_sets_file) which will be
simulated. If not set Neurodamus will choose all non-virtual nodes of all populations.

The Sonata Nodeset file
~~~~~~~~~~~~~~~~~~~~~~~

Nodesets are selectors, in the form of filter expressions or cell IDs, that can be referenced in
several points of the configuration, namely to select the simulation or reporting targets.

Please find the full documentation at
https://sonata-extension.readthedocs.io/en/latest/sonata_nodeset.html


In the current example `most_central_100_SP_PC` must be defined in `node_sets.json`, in this case:

.. code-block:: json

    "most_central_100_SP_PC": {
      "population": "hippocampus_neurons",
      "node_id": [
        11616,
        6392,
        6788,
      ]
    }

Notice that, by default the filtering rules or node IDs try to match against all available
populations, and therefore specifying which population the rules should apply is generally required.


Replay and the connections of virtual populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The edges whose source is a virtual node population can only transmit if a ``synapse_replay`` input spikes their source.
Neurodamus therefore only creates the connections of the sources that spike in the spikes files of the ``synapse_replay`` inputs.
This saves the memory of the synapses that would stay silent, e.g. about 20 times fewer synapses when 5% of the sources are replayed.
The edges of a virtual population that no input replays are not created at all.
The ``Source`` and ``Target`` of the inputs are not considered, so the connections created are a superset of the ones that the replay activates, and the results of the simulation do not change.

A cell with ``exc_mini_frequency`` or ``inh_mini_frequency`` greater than zero in its node population keeps all of its connections, because spontaneous minis fire in all the synapses of the cell, replayed or not.

Connections are only skipped when every part of the simulation is known not to need the silent ones, so that anything new or unknown keeps all the connections:

- Projections: only ``chemical`` and ``electrical`` edges. Neuromodulatory edges attach to the closest synapse of a cell, which must exist; astrocytes and other types are not known to be safe.
- Synapses: only the default helpers and the ``modoverride`` ``DetAMPANMDA`` and ``DetGABAAB``, whose mechanisms carry no current until an event arrives. ``GluSynapse`` does: its VDCC current follows the voltage of the cell.
- Inputs: ``synapse_replay`` and the inputs that act on the membrane (clamps, noise, pulses, the extracellular field, the replay of a compartment report).
- ``connection_overrides``: ``weight``, ``delay``, ``synapse_configure``, ``synapse_delay_override``, the neuromodulation parameters, ``spont_minis`` of zero and the ``modoverride`` above.
- Reports: of type ``compartment``, ``compartment_set``, ``summation`` or ``lfp``, and of no variable of a mechanism that receives events (a synapse). Electrode currents such as ``IClamp`` do not count.

All the connections are also created when the model is built in more than one cycle (CoreNEURON), or the Replay feature is disabled.
When the connections are kept for one of these reasons, the log says which: ``Creating all the connections, needed by: ...``.

The log shows ``Creating connections only from N replayed sources`` for each projection where connections are skipped.
The dry run (``--dry-run``) does not skip connections, so it overestimates the memory of these simulations.


Additional Examples
-------------------

You can find a number of examples of curated Sonata simulations in the
`blueconfigs repository <https://github.com/BlueBrain/blueconfigs>`__

Here's a quick list of them which can be used as inspiration:

.. list-table:: Example Sonata
   :widths: 26 26 26 22
   :header-rows: 1

   * - Circuit kind
     - Simulation Config
     - Circuit config
     - Node Sets
   * - Hippocampus
     - `simulation_config.json <https://github.com/BlueBrain/blueconfigs/blob/main/sonataconf-quick-hip-multipopulation/simulation_config.json>`__
     - `circuit_config.json <https://github.com/BlueBrain/blueconfigs/blob/main/sonataconf-quick-hip-multipopulation/circuit_config.json>`__
     - `node_sets.json <https://github.com/BlueBrain/blueconfigs/blob/main/sonataconf-quick-hip-multipopulation/node_sets.json>`__
   * - SSCX
     - `simulation_config.json <https://github.com/BlueBrain/blueconfigs/tree/main/sonataconf-quick-scx-multi-circuit/simulation_config.json>`__
     - `circuit_sonata.json <https://github.com/BlueBrain/blueconfigs/tree/main/sonataconf-quick-scx-multi-circuit/circuit_sonata.json>`__
     - `node_sets.json <https://github.com/BlueBrain/blueconfigs/tree/main/sonataconf-quick-scx-multi-circuit/node_sets.json>`__


Supported features
------------------

Here is a summary of main features supported by the Sonata simulation config file. Details on the parameters can be found in `sonata_simulation documentation <https://sonata-extension.readthedocs.io/en/latest/sonata_simulation.html>`_.

.. list-table::
   :header-rows: 1

   * - Component
     - Support
     - Comments
   * - Nodes and Edges
     - Full
     -
   * - NodeSets (multiple populations)
     - Full
     -
   * - Multi-population reports
     - Full
     -
   * - Simulation configuration
     - Full
     -
   * - Sonata specific stimuli
     - Partial
     - Pending features: PulseTI stimuli, Extracellular stimuli.
   * - NGV support
     - Partial
     - Results being validated.
   * - Point Neuron simulation
     - Partial
     - No report. No replay.
   * - Neuromodulation
     - Partial
     - No replay.
   * - Deprecation of BlueConfig sections
     - Partial
     - Modifications, Electrode, Projection [#f1]_.
   * - Non-Sonata Configuration as CLI
     - Full
     - New args: --save=<PATH>, --restore=<PATH>, --lb-mode=[RoundRobin, WholeCell, MultiSplit], --dump-cell-state=<GID>.

.. [#f1] The Projection section is merged into the circuit config file.


.. include:: sonata-faq.rst
