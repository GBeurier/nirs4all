function serveHost()
%SERVEHOST Run Octave models for a pipeline of any language.
%   Core starts it in octave-cli when a recipe names octave:<function>, a
%   regression model on the path of Octave:
%     state = model('fit', x, y, params);
%     y = model('predict', state, x);
%   Each fit starts rand and randn from the seed of its step.
%   The variable NIRS4ALL_HOST_OCTAVE names the octave-cli to use. The frames
%   are those of docs/host_programs.md. MATLAB cannot read bytes from its
%   standard input.
answer(struct('protocol',1,'language','octave','version',['Octave ' version()]),[]);
fitted={};
while true
 sizes=double(fread(stdin,4,'int64=>int64',0,'ieee-le'));
 if numel(sizes)<4, return; end
 call=jsondecode(char(fread(stdin,sizes(1),'uint8=>uint8').'),'makeValidName',false);
 x=numbers(sizes(2),call.rows.x); y=numbers(sizes(3),call.rows.y);
 state=uint8([]); if sizes(4)>=0, state=fread(stdin,sizes(4),'uint8=>uint8'); end
 fields=struct(); block=[];
 try
  switch call.action
   case 'describe'
    if any(exist(call.operator)==[2 3 5 103])
     fields.operator=struct('roles',{{'regressor'}},'capabilities',{{'open_params'}},'inputs',struct('y','required'),'library',NaN);
     if exist(call.operator)==2, digest=hash('sha256',fileread(which(call.operator))); fields.operator.code=digest(1:12); end
    end
   case 'fit'
    seeded=isfield(call.task,'seed') && ~isempty(call.task.seed);
    if seeded, rand('twister',call.task.seed); randn('twister',call.task.seed); drawn=draws(); end
    fitted{end+1}=feval(call.operator,'fit',x,y,call.params); fields.handle=numel(fitted);
    if seeded && ~isequal(drawn,draws()), fields.seeded={'rand and randn'}; end
   case 'load'
    fitted{end+1}=saved(state); fields.handle=numel(fitted);
   case 'predict'
    found=double(feval(call.operator,'predict',fitted{call.handle},x));
    if size(found,1)~=size(x,1), error('the model gives %d rows for %d',size(found,1),size(x,1)); end
    fields.shape=size(found); found=found.'; block=typecast(found(:).','uint8');
   case 'export'
    block=written(fitted{call.handle});
   case 'release'
    fitted{call.handle}=[];
   otherwise
    error('the Octave program does not answer %s',call.action);
  end
 catch failure
  fields=struct('error',struct('message',failure.message,'refused',true)); block=[];
 end
 answer(fields,block);
end
end

function values=numbers(bytes,shape)
values=[];
if bytes>=0, values=reshape(fread(stdin,bytes/8,'double=>double',0,'ieee-le'),shape(2),shape(1)).'; end
end

function states=draws()
states={rand('twister'),randn('twister')};
end

function answer(fields,block)
text=unicode2native(jsonencode(fields),'UTF-8'); lengths=int64([numel(text) numel(block)]);
if isempty(block), lengths(2)=-1; end
fflush(stdout); fwrite(stdout,'N4AHOST1','uint8'); fwrite(stdout,lengths,'int64',0,'ieee-le');
fwrite(stdout,text,'uint8'); fwrite(stdout,block,'uint8'); fflush(stdout);
end

function bytes=written(state)
file=tempname(); remove=onCleanup(@() delete(file)); save('-binary',file,'state');
id=fopen(file,'r'); bytes=fread(id,Inf,'uint8=>uint8').'; fclose(id);
end

function state=saved(bytes)
file=tempname(); remove=onCleanup(@() delete(file));
id=fopen(file,'w'); fwrite(id,bytes,'uint8'); fclose(id);
held=load('-binary',file,'state'); state=held.state;
end
