/* HALL30-BEGIN: a big hall with 30 tables, added so the detector can be trained on up to 30 tables in one frame */
(function(){
 const kinds=['sq2','sq4','sq4','rect6','round6','sq4'];
 const xs=[-8.4,-5.0,-1.7,1.7,5.0,8.4],zs=[-6.2,-3.4,-.6,2.2,5.0];
 const tables=[];let n=0;
 for(const z of zs)for(const x of xs){n++;tables.push(['T'+n,kinds[(n*7)%kinds.length],x,z])}
 RESTS.push({id:'hall30',name:'אולם גדול',ceil:3.6,b:[-11,11,-8.5,8.5],warm:true,tstyle:'cloth',cstyle:'uph',wall:['#c9b79c','#4a3226'],uni:{top:'#161616',apron:'#8a2b2b'},
  zones:[{n:'אולם',r:[-11,11,-8.5,8.5],f:'wood'}],
  walls:[[-11,-8.5,11,-8.5,'wall'],[11,-8.5,11,8.5,'wall'],[11,8.5,-11,8.5,'wall'],[-11,8.5,-11,-8.5,'wall']],
  counters:[{r:[-3,3,7.5,8.5],h:1.05,c:'#3a2a1e',top:'#2b2b2b',k:'pass'}],
  pass:[0,6.9],door:[-9.5,-8.5,0,1],wc:[11,-1,-1,0],
  tables,
  plants:[[-10.4,-7.9],[10.4,-7.9],[-10.4,7.9],[10.4,7.9]],art:[[0,-8.5,0,1],[-11,0,1,0],[11,0,-1,0]],
  cams:[['cam1',[-10.7,3.4,-8.2],[-3,.2,-.5],92],['cam2',[10.7,3.4,-8.2],[3,.2,-.5],92],['cam3',[-10.7,3.4,8.2],[-3,.2,1],92],['cam4',[10.7,3.4,8.2],[3,.2,1],92],['cam5',[0,3.5,-8.3],[0,.1,2.2],104]]});
})();
/* HALL30-END */
