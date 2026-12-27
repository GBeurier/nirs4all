function words = getKeywordRegistry()
%GETKEYWORDREGISTRY The words of the recipe language: a struct array with name, place, status and text.
words = nirs4all.internal.call('recipe-keywords', struct());
end
