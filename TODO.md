## Immediate goals
- [x] edge weight decrementation algorithm
- [ ] get dataset for GNN
- [ ] update GNN.md with plans 
    - [ ] which GNN model
    - [ ] how and where to train
- [x] add test suite for algorithms
- [ ] update readme for incremental algorithms

## Final goals
- [ ] fully functional PoC prototype
- [ ] measure improvement in performance compared to traditional/existing algorithms
- [ ] check adaptability

## Features in the final demo GUI
- [ ] add vehicles in a road : should dynamically change the feature input for the road, automatically run the GNN and render the new edge weight
- [ ] represent the congestion level of each road in some colour
- [ ] highlight the shortest route of a vehicle when asked : run graph solver and fetch results
- [ ] change weather conditions in a road : same as point 1
- [ ] backend should run GNN and get inference for any change in feature input for any road 

## done
- physical graph : OSM
- 170 roads
- mapping cong lvl to travel time
- 

# todo
- road 2 high congestion always

# notes on graph wavenet
- **Deep Spatial-Temporal Graph Modelling**
- `Graph WaveNet` is a deep-learning architecture for **spatio-temporal forecasting on graph-structured data**. It is particularly useful for traffic prediction because it learns both:
    - Spatial dependencies — how traffic conditions at one road influence other roads.
    - Temporal dependencies — how traffic conditions evolve over time.
## architecture
- input traffic history R (T * N * f)
- input projection : traffic features -> hidden representations
- temporal convolution - learns congestion on road X has been increasing across recent time steps
- graph convolution - Combines information from neighboring nodes and other learned dependencies
eg : congestion on X is predictive of congestion on Y
- repeat through multiple blocks
- output projection