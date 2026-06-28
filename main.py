import xml.etree.ElementTree as ET
import math
import heapq
import time
import jwt
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Tuple
from scipy.spatial import KDTree
from sqlalchemy import create_engine,Column,Integer,String
from sqlalchemy.orm import declarative_base,sessionmaker,Session

app = FastAPI(title="Geospatial Routing API")

# Enable Cross-Origin Resource Sharing for the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET_KEY = "super-secret-sde-key"

#connecting db#

SQLALCHEMY_DATABASE_URL = "sqlite:///./geospatial_users.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,connect_args={"check_same_thread":False}
)
SessionLocal = sessionmaker(autocommit = False,autoflush = False,bind = engine)
Base = declarative_base()

class DBUser (Base):
    __tablename__ = "users"
    
    id = Column(Integer,primary_key=True,index=True)
    email = Column(String,unique = True,index=True)
    password = Column(String)
    
Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

#state and pydantic models#

class MapState:
    nodes = {}
    graph = {}
    kd_tree = None
    node_ids_array = []

map_state = MapState()
users_db = {}

class UserAuth(BaseModel):
    email: str
    password: str

class RouteRequest(BaseModel):
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float

class RouteResponse(BaseModel):
    distance_km: float
    time_minutes: float
    nodes_explored: int
    path_coordinates: List[List[float]]

ROAD_CONFIG = {
    'motorway':      {'speed': 90, 'rank': 5},
    'trunk':         {'speed': 80, 'rank': 4},
    'primary':       {'speed': 60, 'rank': 3},
    'secondary':     {'speed': 50, 'rank': 2},
    'tertiary':      {'speed': 40, 'rank': 1},
    'unclassified':  {'speed': 30, 'rank': 0},
    'residential':   {'speed': 20, 'rank': 0}
}
MAX_SPEED = 90.0

def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = math.sin(math.radians(lat2 - lat1) / 2.0)**2 + \
        math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2.0)**2
    return 6371.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def load_graph_into_memory(osm_file: str):
    print("Loading OSM graph data into memory...")
    context = ET.iterparse(osm_file, events=('start', 'end'))
    nodes, graph = {}, {}
    
    current_way, hw_type = [], None
    for event, elem in context:
        if event == 'end' and elem.tag == 'node':
            nodes[int(elem.attrib['id'])] = (float(elem.attrib['lat']), float(elem.attrib['lon']))
            elem.clear()
        elif event == 'start' and elem.tag == 'way':
            current_way, hw_type = [], None
        elif event == 'end' and elem.tag == 'nd' and current_way is not None:
            current_way.append(int(elem.attrib['ref']))
        elif event == 'end' and elem.tag == 'tag' and elem.attrib.get('k') == 'highway':
            hw_type = elem.attrib.get('v')
        elif event == 'end' and elem.tag == 'way':
            if hw_type in ROAD_CONFIG and len(current_way) > 1:
                speed = ROAD_CONFIG[hw_type]['speed']
                rank = ROAD_CONFIG[hw_type]['rank']
                for i in range(len(current_way) - 1):
                    u, v = current_way[i], current_way[i+1]
                    if u in nodes and v in nodes:
                        dist = haversine(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1])
                        time_cost = (dist / speed) * 60.0
                        
                        if u not in graph: graph[u] = []
                        if v not in graph: graph[v] = []
                        graph[u].append((v, time_cost, rank, dist))
                        graph[v].append((u, time_cost, rank, dist))
            elem.clear()
            
    coords, node_ids = [], []
    for node_id, (lat, lon) in nodes.items():
        if node_id in graph:
            coords.append([lat, lon])
            node_ids.append(node_id)
            
    map_state.nodes = nodes
    map_state.graph = graph
    map_state.kd_tree = KDTree(coords)
    map_state.node_ids_array = node_ids
    print("Server Map Engine Ready!")

@app.on_event("startup")
def startup_event():
    # Make sure your map file matches this name exactly in your root directory
    load_graph_into_memory("bhubaneswar.osm")

def run_bidirectional_astar(source: int, target: int) -> Tuple[float, float, int, List[int]]:
    nodes, graph = map_state.nodes, map_state.graph
    if source == target: return 0, 0, 1, [source]

    def h_time(u, goal):
        return (haversine(nodes[u][0], nodes[u][1], nodes[goal][0], nodes[goal][1]) / MAX_SPEED) * 60.0

    def p_f(u): return (h_time(u, target) - h_time(source, u)) / 2.0
    def p_b(u): return (h_time(source, u) - h_time(u, target)) / 2.0

    pq_f, pq_b = [(p_f(source), source, 0)], [(p_b(target), target, 0)]
    g_f, g_b = {source: 0}, {target: 0}
    dist_f, dist_b = {source: 0}, {target: 0}
    parent_f, parent_b = {source: None}, {target: None}
    visited_f, visited_b = set(), set()
    best_time, best_meeting_node = float('inf'), None

    while pq_f and pq_b:
        if pq_f:
            _, u, curr_rank_f = heapq.heappop(pq_f)
            if u not in visited_f:
                visited_f.add(u)
                if u in visited_b and g_f[u] + g_b[u] < best_time:
                    best_time = g_f[u] + g_b[u]; best_meeting_node = u

                for v, edge_time, edge_rank, edge_dist in graph.get(u, []):
                    penalty = 5.0 if edge_rank < curr_rank_f else 0 
                    new_time = g_f[u] + edge_time + penalty
                    if v not in g_f or new_time < g_f[v]:
                        g_f[v] = new_time; dist_f[v] = dist_f[u] + edge_dist
                        parent_f[v] = u; heapq.heappush(pq_f, (new_time + p_f(v), v, max(curr_rank_f, edge_rank)))

        if pq_b:
            _, v, curr_rank_b = heapq.heappop(pq_b)
            if v not in visited_b:
                visited_b.add(v)
                if v in visited_f and g_f[v] + g_b[v] < best_time:
                    best_time = g_f[v] + g_b[v]; best_meeting_node = v

                for nxt, edge_time, edge_rank, edge_dist in graph.get(v, []):
                    penalty = 5.0 if edge_rank < curr_rank_b else 0
                    new_time = g_b[v] + edge_time + penalty
                    if nxt not in g_b or new_time < g_b[nxt]:
                        g_b[nxt] = new_time; dist_b[nxt] = dist_b[v] + edge_dist
                        parent_b[nxt] = v; heapq.heappush(pq_b, (new_time + p_b(nxt), nxt, max(curr_rank_b, edge_rank)))

        if pq_f and pq_b and (pq_f[0][0] - p_f(pq_f[0][1])) + (pq_b[0][0] - p_b(pq_b[0][1])) >= best_time: 
            break

    if best_meeting_node is None: return 0, 0, 0, []
    path = []
    curr = best_meeting_node
    while curr is not None:
        path.append(curr); curr = parent_f.get(curr)
    path.reverse()
    curr = parent_b.get(best_meeting_node)
    while curr is not None:
        path.append(curr); curr = parent_b.get(curr)

    return dist_f[best_meeting_node] + dist_b[best_meeting_node], best_time, len(visited_f) + len(visited_b), path

#API Endpoints

@app.post("/auth/signup")
def signup(user: UserAuth, db:Session = Depends(get_db)):
    db_user = db.query(DBUser).filter(DBUser.email == user.email).first()
    if db_user: 
        raise HTTPException(status_code=400, detail="User already exists")
    new_user=DBUser(email=user.email,password=user.password)
    db.add(new_user)
    db.commit()

@app.post("/auth/login")
def login(user: UserAuth,db:Session = Depends(get_db)):
    db_user = db.query(DBUser).filter(DBUser.email == user.email).first()
    if not db_user or db_user.password!=user.password:
        raise HTTPException(status_code=401,detail="Invalid Credentials")
    token = jwt.encode({"email":db_user.email},SECRET_KEY,algorithm="HS256")
    if isinstance(token, bytes): token = token.decode("utf-8")
    return {"token": token}
    

@app.post("/api/route", response_model=RouteResponse)
def calculate_route(request: RouteRequest, token: str):
    try:
        jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

    _, start_idx = map_state.kd_tree.query([request.start_lat, request.start_lon])
    _, end_idx = map_state.kd_tree.query([request.end_lat, request.end_lon])
    
    dist_km, time_mins, explored, path_nodes = run_bidirectional_astar(
        map_state.node_ids_array[start_idx], map_state.node_ids_array[end_idx]
    )

    if not path_nodes: raise HTTPException(status_code=404, detail="No route found.")
    return RouteResponse(
        distance_km=round(dist_km, 2), time_minutes=round(time_mins, 2), nodes_explored=explored,
        path_coordinates=[[map_state.nodes[nid][1], map_state.nodes[nid][0]] for nid in path_nodes]
    )