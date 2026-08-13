# Day 19 — K-Means Clustering from Scratch + Convergence Visualizer

## Problem Statement
Build K-Means clustering from scratch — an unsupervised algorithm that groups 
data into k clusters without labels. Implement convergence tracking and the 
elbow method for choosing optimal k.

## Core Questions
- How does K-Means find clusters without labels?
- What is inertia and how does it measure cluster quality?
- How does the elbow method help choose k?
- Why is K-Means sensitive to initialization?

## Requirements
- KMeans with fit, predict, and convergence tracking
- Random centroid initialization with no duplicates
- Inertia history stored at each iteration
- Three visualizations: cluster assignments, convergence curve, elbow plot
- Works for both 1D and multi-dimensional data