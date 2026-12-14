'''
Illustrate dynamic layers
'''

import covasim as cv
import numpy as np
import sciris as sc

class CustomLayer(cv.Layer):
    ''' Create a custom layer that updates daily based on supplied contacts '''

    def __init__(self, contact_data, **kwargs):
        ''' Store the contact data '''
        super().__init__(**kwargs)
        self.contact_data = contact_data
        return

    def step(self):
        ''' Update the contacts '''
        uids = self.sim.people.indices() # The people who are alive
        n_new = self.contact_data[self.ti] # Pull out today's contacts
        self.edges.p1     = uids[cv.choose_r(max_n=len(uids), n=n_new)] # Choose with replacement
        self.edges.p2     = uids[cv.choose_r(max_n=len(uids), n=n_new)] # Paired contact
        self.edges.weight = np.ones(n_new, dtype=cv.default_float) # Per-contact transmission (just 1.0)
        return


# Define some simple parameters
pars = sc.objdict(
    pop_size = 1000,
    n_days = 90,
)

# Create the custom layer, to use instead of the default one ('a')
contact_data = np.random.randint(pars.pop_size*10, pars.pop_size*20, size=pars.n_days+1) # Generate a number of contacts for each day
layer = CustomLayer(contact_data, name='a')

# Set up and run the simulation
base_sim = cv.Sim(pars, label='Default simulation')
sim = cv.Sim(pars, networks=layer, label='Dynamic layers')

# Run and plot
if __name__ == '__main__':
    msim = cv.parallel(base_sim, sim)
    msim.plot()
