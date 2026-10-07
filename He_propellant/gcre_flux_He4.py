  # GCRE model input file
# Dr. Watson & Dr. McDevitt -FAMMOS Research Group
# Title: Gas Core Reactor Modeling with Spherical Geometry containing U-233 

import openmc
import numpy as np
import pandas as pd


# -------------------------------- Defining materials --------------------------------

fuel = openmc.Material(name= "U233")
fuel.temperature = 55000
import matplotlib.pyplot as plt

# Add nuclides to fuel

fuel.add_nuclide('U233', 1.0, 'wo')
fuel.set_density('g/cm3', 0.051608821)

hydrogen_propellent= openmc.Material(name="He4")
hydrogen_propellent.temperature = 15000
hydrogen_propellent.add_nuclide('He4', 1.0,'wo')
hydrogen_propellent.set_density('g/cm3', 0.003250184)

porus_wall = openmc.Material(name="SiC")
porus_wall.temperature = 2500
porus_wall.add_nuclide('Si28', 0.699917497,'wo')
porus_wall.add_nuclide('C12', 0.299318121,'wo')
porus_wall.add_nuclide('H1', 0.000764382,'wo')
porus_wall.set_density('g/cm3', 2.56996364)

hydrogen_coolant= openmc.Material(name="He4")
hydrogen_coolant.temperature = 1200
hydrogen_coolant.add_nuclide('He4', 1.0,'wo')
hydrogen_coolant.set_density('g/cm3', 0.081254608)

reflector = openmc.Material(name="Be")
reflector.temperature = 1200
reflector.add_nuclide('Be9', 1.0,'wo')
reflector.set_density('g/cm3', 1.729)

pressure_vessel = openmc.Material(name="Ti")
pressure_vessel.temperature = 900
pressure_vessel.add_nuclide('O16', 0.002000, 'wo')
pressure_vessel.add_nuclide('Al27', 0.060000, 'wo')
pressure_vessel.add_nuclide('V50', 0.040000, 'wo')
pressure_vessel.add_nuclide('Fe56', 0.002500, 'wo')
pressure_vessel.add_nuclide('Ti48', 0.895500, 'wo')
pressure_vessel.set_density('g/cm3', 4.43000000)


materials = openmc.Materials([fuel, hydrogen_propellent, porus_wall, hydrogen_coolant, reflector, pressure_vessel])
materials.export_to_xml()


# ---------------------------------- Defining Geometry -------------------------------------

# Gcre spherical cell geometry

fuel_outer_radius = openmc.Sphere(r=124.7736849)
cavity_inner_radius = openmc.Sphere(r=213.36000)
cavity_outer_radius = openmc.Sphere(r=213.86000)
coolant_radius = openmc.Sphere(r=214.86000)
reflector_radius = openmc.Sphere(r=245.34000)
pressure_vessel_wall_radius = openmc.Sphere(r=275.82000,boundary_type='vacuum')

fuel_region = -fuel_outer_radius
hydrogen_propellent_region = +fuel_outer_radius & -cavity_inner_radius
porus_wall_region = +cavity_inner_radius & -cavity_outer_radius
coolant_region = +cavity_outer_radius & -coolant_radius
reflector_region = +coolant_radius & -reflector_radius
pressure_vessel_wall_region = +reflector_radius & -pressure_vessel_wall_radius

fuel_space = openmc.Cell(name='fuel space')
fuel_space.fill = fuel
fuel_space.region = fuel_region

gap = openmc.Cell(name='hydrogen gap')
gap.fill = hydrogen_propellent
gap.region = hydrogen_propellent_region

wall_boundary = openmc.Cell(name='wall boundary')
wall_boundary.fill = porus_wall
wall_boundary.region = porus_wall_region

coolant = openmc.Cell(name='coolant')
coolant.fill = hydrogen_coolant
coolant.region = coolant_region

Bereflector = openmc.Cell(name='Be reflector')
Bereflector.fill = reflector
Bereflector.region = reflector_region

vessel = openmc.Cell(name='vessel')
vessel.fill = pressure_vessel
vessel.region = pressure_vessel_wall_region

#void = openmc.Cell(name='void')
#void.region = void_region

root_universe = openmc.Universe(cells=(fuel_space, gap, wall_boundary, coolant, Bereflector, vessel))
geometry = openmc.Geometry(root_universe)
geometry.export_to_xml()

# ------------------------ Starting source and settings ----------------------------

# Create a point source
point = openmc.stats.Point((0, 0, 0))
source = openmc.IndependentSource(space=point)
settings = openmc.Settings()
settings.temperature = {'method': 'interpolation'}
settings.source = source
settings.batches = 500
settings.inactive = 50
settings.particles = 10000
settings.export_to_xml()

# --------------------------- User-defined tallies ---------------------------------

cell_filter = openmc.CellFilter([fuel_space,gap, wall_boundary, coolant, Bereflector, vessel])
tallies_file = openmc.Tallies()
# Create a mesh (for spatial flux distribution)
energy_bins = np.logspace(-9,10,401)
energy_filter = openmc.EnergyFilter(energy_bins)

# Create tally
tally = openmc.Tally(name="flux tally")
tally.filters = [cell_filter,energy_filter]
tally.scores = ["flux"]
# Add to tallies collection
tallies_file.append(tally)

# create kappa_fission tally
tally = openmc.Tally(name="kappa_fission_tally")
tally.scores = ["kappa-fission"]
tallies_file.append(tally)

rx_rate = openmc.Tally(name='rx rate')
rx_rate.scores = ['fission']
tallies_file.append(rx_rate)

nu_production = openmc.Tally(name='nu production ')
nu_production.scores = ['nu-fission']
tallies_file.append(nu_production)

tallies_file.export_to_xml()

openmc.run()


# Geometry plotting

plot = openmc.Plot.from_geometry(geometry)
plot.color_by = 'material'
plot.colors = colors = {
    fuel: 'red',
    hydrogen_propellent: 'blue',
    porus_wall: 'yellow',
    hydrogen_coolant : 'green',
    reflector : 'orange',
    pressure_vessel : 'pink'
}
plot.to_ipython_image()

with openmc.StatePoint('statepoint.500.h5') as sp:
    tally = sp.get_tally(name='flux tally')
    df = tally.get_pandas_dataframe()
    
df
df.to_csv('flux_spectrum.csv', index=False)

# ---------------------------------- End of File ----------------------------------------