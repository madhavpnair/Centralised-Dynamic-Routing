## Immediate goals
- [x] edge weight decrementation algorithm
- [x] get dataset for GNN
- [x] update GNN.md with plans 
    - [x] which GNN model
    - [x] how and where to train
- [x] add test suite for algorithms
- [x] update readme for incremental algorithms

## Final goals
- [x] fully functional PoC prototype
- [x] measure improvement in performance compared to traditional/existing algorithms
- [ ] check adaptability

## Features in the final demo GUI
- [x] add vehicles in a road : should dynamically change the feature input for the road, automatically run the GNN and render the new edge weight
- [x] represent the congestion level of each road in some colour
- [x] highlight the shortest route of a vehicle when asked : run graph solver and fetch results
- [x] change weather conditions in a road : same as point 1
- [x] backend should run GNN and get inference for any change in feature input for any road 
