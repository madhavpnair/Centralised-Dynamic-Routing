"""Map label placement in screen pixels; road coordinates stay unchanged."""
import math


def place_road_labels(points, bounds, width=1100, height=850):
    xmin, xmax, ymin, ymax = bounds
    scale = min(width/max(xmax-xmin,1), height/max(ymax-ymin,1))
    cx, cy = (xmin+xmax)/2, (ymin+ymax)/2
    occupied, placements = [], []
    for x,y,text in points:
        px, py = width/2+(x-cx)*scale, height/2+(y-cy)*scale
        half_width = max(15,len(text)*3.6+9)
        best = None
        for radius in (20,36,54,74,98,126):
            for angle in (90,270,0,180,45,135,225,315):
                dx, dy = radius*math.cos(math.radians(angle)), radius*math.sin(math.radians(angle))
                box = (px+dx-half_width,py+dy-13,px+dx+half_width,py+dy+13)
                if box[0]<5 or box[1]<5 or box[2]>width-5 or box[3]>height-5:
                    continue
                overlap = sum(
                    max(0,min(box[2],b[2])-max(box[0],b[0])+6) *
                    max(0,min(box[3],b[3])-max(box[1],b[1])+6)
                    for b in occupied)
                score = overlap*1000+radius
                if best is None or score < best[0]:
                    best=(score,dx,dy,box)
        if best is None:
            best=(0,0,20,(px-half_width,py+7,px+half_width,py+33))
        _,dx,dy,box=best
        occupied.append(box)
        placements.append((dx,dy))
    return placements

